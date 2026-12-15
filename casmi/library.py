"""The reference spectral library: 2.54M labelled train spectra, indexed for
neutral-mass windowed retrieval.

Two searches hang off this index:

* **direct**  - entropy similarity inside a tight mass window.  This is the
  class-1 channel (~16% of the test, but ~0.15 of the leaderboard on its own).
* **analog**  - mass-shifted entropy similarity inside a wide (+/- 200 Da)
  window over one representative spectrum per structure.  This is how the
  class-2 molecules (~45% of the test) are reached: their own spectra are not
  in the library, but a close scaffold is.

Everything is pre-cleaned once at index time because cleaning does not depend
on the query.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .chemistry import formula_mass, neutral_mass, standard_key
from .config import Config
from .similarity import search_scores, search_scores_shifted
from .spectrum import clean, merge_spectra

LIB_COLUMNS = [
    "ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula",
    "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
]


def structure_table(train_path: str, cache: str = "", workers: int = 0) -> pd.DataFrame:
    """Unique training structures with the *metric* identity (tautomer-canonical).

    The metric canonicalises tautomers, so two training rows that differ only by
    a tautomer share one key and must share one candidate slot.  Roughly 6.4% of
    the training rows have a canonical key different from their stored
    ``inchikey14`` first block, so this pass cannot be skipped.
    """
    try:
        import rdkit
        rdkit_version = str(rdkit.__version__)
    except ImportError:
        rdkit_version = "unavailable"
    cache_meta = f"{cache}.meta.json" if cache else ""
    if cache and os.path.exists(cache) and os.path.exists(cache_meta):
        try:
            with open(cache_meta, encoding="utf-8") as fh:
                meta = json.load(fh)
            if (meta.get("rdkit_version") == rdkit_version
                    and meta.get("train_size") == os.path.getsize(train_path)):
                return pd.read_parquet(cache)
            print("[library] rebuilding structure cache: RDKit/data signature changed", flush=True)
        except (OSError, ValueError, TypeError):
            print("[library] rebuilding structure cache: invalid metadata", flush=True)
    elif cache and os.path.exists(cache):
        print("[library] rebuilding legacy structure cache without metric-version metadata", flush=True)
    t0 = time.time()
    cols = ["inchikey14", "normalized_smiles", "molecular_formula"]
    df = pq.read_table(train_path, columns=cols).to_pandas()
    df = df.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")
    df = df.reset_index(drop=True)

    from multiprocessing import Pool

    from .config import resolve_workers

    smiles = df.normalized_smiles.fillna("").tolist()
    workers = resolve_workers(workers)
    keys: List[Optional[str]] = []
    try:
        with Pool(workers) as pool:
            for i, key in enumerate(pool.imap(_metric_key, smiles, chunksize=500), 1):
                keys.append(key)
                if i % 25000 == 0 or i == len(smiles):
                    print(f"[library] metric keys {i:,}/{len(smiles):,} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    except Exception as exc:  # pragma: no cover - restricted environments
        print(f"[library] pool stopped ({exc}); finishing serially", flush=True)
        keys.extend(_metric_key(s) for s in smiles[len(keys):])
    df["key"] = keys
    df["key"] = df["key"].fillna(df.inchikey14.str[:14])
    df["exact_mass"] = [_formula_or_nan(f) for f in df.molecular_formula]
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        df.to_parquet(cache, index=False)
        meta = {
            "rdkit_version": rdkit_version,
            "train_size": os.path.getsize(train_path),
            "n_structures": len(df),
            "n_metric_keys": int(df.key.nunique()),
        }
        with open(cache_meta, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, sort_keys=True)
            fh.write("\n")
    print(f"[library] {len(df):,} structures, metric keys {df.key.nunique():,} "
          f"({time.time() - t0:.1f}s)", flush=True)
    return df


def _metric_key(smiles: str) -> Optional[str]:
    from .chemistry import metric_key

    return metric_key(smiles)


def _formula_or_nan(formula) -> float:
    if isinstance(formula, str) and formula:
        return formula_mass(formula)
    return float("nan")


def _clean_stream(path: str, pos_of_file: np.ndarray, cfg: Config):
    """Clean every kept spectrum while streaming ``ms2_*`` off disk.

    Returns ``(offsets, mz, inten)`` with spectra laid out in neutral-mass
    order.  Raw rows are released batch by batch; cleaned chunks are scattered
    into the final arrays one at a time, so peak RAM is roughly the cleaned
    store (plus one copy of it during the final scatter).
    """
    lib_cfg = cfg.library
    pf = pq.ParquetFile(path)
    chunk_mz: List[Optional[np.ndarray]] = []
    chunk_int: List[Optional[np.ndarray]] = []
    chunk_pos: List[int] = []
    start = 0
    kept = 0
    next_report = 500_000
    t0 = time.time()
    for batch in pf.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"],
                                 batch_size=32768):
        view = batch.to_pandas()
        mzs = view.ms2_mzs.to_numpy()
        ints = view.ms2_normalized_intensities.to_numpy()
        for i in range(len(view)):
            p = int(pos_of_file[start + i])
            if p < 0:
                continue
            cm, ci = clean(np.asarray(mzs[i], np.float32), np.asarray(ints[i], np.float32),
                           floor=lib_cfg.int_floor, topk=lib_cfg.max_peaks,
                           power=lib_cfg.int_power, ent_weight=lib_cfg.entropy_weight)
            chunk_mz.append(cm)
            chunk_int.append(ci)
            chunk_pos.append(p)
            kept += 1
        start += len(view)
        if kept >= next_report:
            print(f"[library] cleaned {kept:,} spectra ({time.time() - t0:.0f}s)", flush=True)
            next_report += 500_000
        del view, mzs, ints

    n = len(chunk_pos)
    if n == 0:
        empty_i64, empty_f32 = np.zeros(1, np.int64), np.empty(0, np.float32)
        return empty_i64, empty_f32, empty_f32.copy()

    pos_arr = np.fromiter(chunk_pos, dtype=np.int64, count=n)
    lengths = np.fromiter((c.size for c in chunk_mz), dtype=np.int64, count=n)
    len_final = np.empty(n, dtype=np.int64)
    len_final[pos_arr] = lengths
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(len_final, out=offsets[1:])
    total = int(offsets[-1])
    mz_flat = np.empty(total, dtype=np.float32)
    int_flat = np.empty(total, dtype=np.float32)
    for j in range(n):
        p = int(pos_arr[j])
        a, b = int(offsets[p]), int(offsets[p + 1])
        mz_flat[a:b] = chunk_mz[j]
        int_flat[a:b] = chunk_int[j]
        chunk_mz[j] = chunk_int[j] = None   # free as we go
    print(f"[library] scatter done: {n:,} spectra / {total:,} peaks "
          f"({time.time() - t0:.0f}s)", flush=True)
    return offsets, mz_flat, int_flat


@dataclass
class Hits:
    """Best direct-library similarity per metric key for one molecule."""

    scores: Dict[int, float]
    support: Dict[int, int]

    @classmethod
    def empty(cls) -> "Hits":
        return cls({}, {})

    def update(self, key: int, score: float) -> None:
        if score > self.scores.get(key, -1.0):
            self.scores[key] = score
            self.support[key] = self.support.get(key, 0) + 1


class SpectralLibrary:
    """Flat, mass-sorted peak store plus the structure table."""

    def __init__(self, offsets, mz, inten, nm, key_code, structures: pd.DataFrame,
                 cfg: Optional[Config] = None):
        self.offsets = offsets          # int64, len = n_spectra + 1
        self.mz = mz                    # float32, cleaned
        self.inten = inten              # float32, cleaned, L1 + entropy weighted
        self.nm = nm                    # float64 neutral mass (sorted ascending)
        self.key_code = key_code        # int32 -> row of self.structures
        self.structures = structures.reset_index(drop=True)
        self.cfg = cfg or Config()
        self._key_to_code = None
        self.valid = np.ones(len(self.nm), dtype=bool)

    # -- construction -------------------------------------------------------
    @classmethod
    def build(cls, cfg: Config, structures: Optional[pd.DataFrame] = None,
              exclude_positions: Optional[set] = None) -> "SpectralLibrary":
        """Index the library in two passes so peak memory stays bounded.

        Pass A reads only the small metadata columns: filters (ingest libs,
        pseudo-test rows, sampling, per-structure cap) and the neutral-mass
        order are all decided there.  Pass B streams ``ms2_*`` row groups,
        cleans each kept spectrum and scatters it straight into its final
        (mass-sorted) slot, so the raw frame is never materialised twice.

        ``_row_pos`` is always the *global* train row index, which is what
        ``validation.build_pseudo_test`` writes into ``exclude_positions``.
        """
        lib_cfg = cfg.library
        t0 = time.time()
        path = cfg.paths.train
        if structures is None:
            structures = structure_table(
                path,
                cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                workers=cfg.num_threads,
            )

        # -- pass A: metadata only -----------------------------------------
        frame = pq.read_table(path, columns=[
            "ingest_lib", "inchikey14", "precursor_mz", "adduct", "molecular_formula",
        ]).to_pandas()
        n_file = len(frame)
        frame["_row_pos"] = np.arange(n_file, dtype=np.int64)
        if lib_cfg.ingest_libs:
            frame = frame[frame.ingest_lib.isin(list(lib_cfg.ingest_libs))].reset_index(drop=True)
            print(f"[library] {len(frame):,} spectra in ingest_libs={lib_cfg.ingest_libs}", flush=True)
        if exclude_positions:
            excl = set(int(x) for x in exclude_positions)
            before = len(frame)
            frame = frame[~frame._row_pos.isin(excl)].reset_index(drop=True)
            print(f"[library] excluded {before - len(frame):,} pseudo-test spectra", flush=True)
        if lib_cfg.max_spectra and len(frame) > lib_cfg.max_spectra:
            frame = frame.sample(n=lib_cfg.max_spectra, random_state=cfg.seed).reset_index(drop=True)
        if lib_cfg.max_per_structure:
            frame = frame.assign(_pick=np.random.RandomState(cfg.seed).rand(len(frame)))
            frame = (frame.sort_values("_pick", kind="mergesort")
                     .groupby("inchikey14", sort=False).head(int(lib_cfg.max_per_structure))
                     .drop(columns="_pick").reset_index(drop=True))
            print(f"[library] capped at {lib_cfg.max_per_structure} spectra/structure", flush=True)

        nm = neutral_mass(frame.precursor_mz.to_numpy(np.float64), frame.adduct.values)
        missing = ~np.isfinite(nm)
        if missing.any():
            nm[missing] = [_formula_or_nan(f) for f in frame.molecular_formula.values[missing]]
        keep = np.isfinite(nm)
        if not keep.all():
            frame, nm = frame[keep].reset_index(drop=True), nm[keep]

        ik2row = {ik: i for i, ik in enumerate(structures.inchikey14)}
        key_code = np.array([ik2row.get(ik, -1) for ik in frame.inchikey14], dtype=np.int32)
        keep = key_code >= 0
        if not keep.all():
            frame, nm, key_code = frame[keep].reset_index(drop=True), nm[keep], key_code[keep]
        print(f"[library] {len(frame):,} spectra to index", flush=True)

        # neutral-mass ascending; map global train row -> final slot
        order = np.argsort(nm, kind="mergesort")
        file_rows = frame._row_pos.to_numpy(np.int64)[order]
        nm, key_code = nm[order], key_code[order]
        pos_of_file = np.full(n_file, -1, dtype=np.int64)
        pos_of_file[file_rows] = np.arange(len(file_rows), dtype=np.int64)
        del frame

        offsets, mz_flat, int_flat = _clean_stream(path, pos_of_file, cfg)
        lib = cls(offsets, mz_flat, int_flat, nm, key_code, structures, cfg)
        print(f"[library] indexed {len(lib.nm):,} spectra / "
              f"{len(structures):,} structures / {int(offsets[-1]):,} peaks "
              f"({time.time() - t0:.1f}s)", flush=True)
        lib._build_representatives()
        return lib

    def _build_representatives(self) -> None:
        """Richest spectrum per metric key - the analog search works off these."""
        npk = np.diff(self.offsets)
        valid = getattr(self, "valid", None)
        if valid is None:
            valid = np.ones(len(self.nm), dtype=bool)
        best: Dict[int, int] = {}
        codes = self.key_code
        for i in range(len(codes)):
            if not valid[i]:
                continue
            c = int(codes[i])
            if c < 0:
                continue
            if c not in best or npk[i] > npk[best[c]]:
                best[c] = i
        reps = np.fromiter(sorted(best.values()), dtype=np.int64)
        rep_nm = self.nm[reps]
        o = np.argsort(rep_nm, kind="mergesort")
        self.rep = reps[o]
        self.rep_nm = rep_nm[o]
        self.rep_code = codes[self.rep]

    # -- validation support -------------------------------------------------
    def purge(self, keys: Iterable[str]) -> "SpectralLibrary":
        """Hide every spectrum of ``keys`` (class-2-like hold-out).

        Returned library shares the peak arrays; only the validity mask and the
        representative set are rebuilt, so purging is cheap.
        """
        import copy

        codes = {self.key_to_code[k] for k in keys if k in self.key_to_code}
        lib = copy.copy(self)
        lib.valid = np.array([int(c) not in codes for c in self.key_code], dtype=bool)
        lib._key_to_code = self._key_to_code
        lib._build_representatives()
        return lib

    # -- io -----------------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, offsets=self.offsets, mz=self.mz, inten=self.inten,
                            nm=self.nm, key_code=self.key_code, rep=self.rep,
                            rep_nm=self.rep_nm, rep_code=self.rep_code)
        self.structures.to_parquet(path + ".structures.parquet", index=False)

    @classmethod
    def load(cls, path: str, cfg: Optional[Config] = None) -> "SpectralLibrary":
        z = np.load(path, allow_pickle=False)
        structures = pd.read_parquet(path + ".structures.parquet")
        lib = cls(z["offsets"], z["mz"], z["inten"], z["nm"], z["key_code"], structures, cfg)
        lib.rep, lib.rep_nm, lib.rep_code = z["rep"], z["rep_nm"], z["rep_code"]
        return lib

    # -- lookup -------------------------------------------------------------
    @property
    def key_to_code(self) -> Dict[str, int]:
        if self._key_to_code is None:
            self._key_to_code = {k: i for i, k in enumerate(self.structures.key)}
        return self._key_to_code

    def window(self, target: float, ppm: float) -> np.ndarray:
        lo = np.searchsorted(self.nm, target * (1 - ppm / 1e6), "left")
        hi = np.searchsorted(self.nm, target * (1 + ppm / 1e6), "right")
        cand = np.arange(lo, hi, dtype=np.int64)
        if cand.size and not self.valid.all():
            cand = cand[self.valid[cand]]
        return cand

    def smiles_for_codes(self, codes: Iterable[int]) -> List[str]:
        smiles = self.structures.normalized_smiles.values
        return [smiles[c] for c in codes]

    def key_for_code(self, code: int) -> str:
        return self.structures.key.values[code]

    # -- searches -----------------------------------------------------------
    def search_direct(self, spectra: Sequence[Tuple[np.ndarray, np.ndarray]], target: float,
                      ppm: Optional[float] = None) -> Hits:
        cfg = self.cfg.library
        ppm = cfg.ppm_window if ppm is None else ppm
        cand = self.window(target, ppm)
        if cand.size == 0 and ppm < cfg.ppm_fallback:
            cand = self.window(target, cfg.ppm_fallback)
        hits = Hits.empty()
        if cand.size == 0:
            return hits
        for mz, inten in spectra:
            qm, qp = clean(np.asarray(mz, np.float32), np.asarray(inten, np.float32),
                           floor=cfg.int_floor, topk=cfg.max_peaks,
                           power=cfg.int_power, ent_weight=cfg.entropy_weight)
            if qm.size == 0:
                continue
            scores = search_scores(qm, qp, cand, self.offsets, self.mz, self.inten,
                                   cfg.mz_tol, cfg.int_floor, cfg.max_peaks,
                                   cfg.int_power, cfg.entropy_weight, 0)
            for c, s in zip(cand, scores):
                hits.update(int(self.key_code[c]), float(s))
        return hits

    def search_analog(self, spectra: Sequence[Tuple[np.ndarray, np.ndarray]], target: float,
                      window_da: float, top_n: int, sim_power: float = 4.0) -> List[Tuple[int, float]]:
        cfg = self.cfg.library
        lo = np.searchsorted(self.rep_nm, target - window_da, "left")
        hi = np.searchsorted(self.rep_nm, target + window_da, "right")
        if hi <= lo:
            return []
        cand = self.rep[lo:hi]
        shifts = (target - self.rep_nm[lo:hi]).astype(np.float32)
        codes = self.rep_code[lo:hi]
        best: Dict[int, float] = {}
        for mz, inten in spectra:
            qm, qp = clean(np.asarray(mz, np.float32), np.asarray(inten, np.float32),
                           floor=cfg.int_floor, topk=cfg.max_peaks,
                           power=cfg.int_power, ent_weight=cfg.entropy_weight)
            if qm.size == 0:
                continue
            scores = search_scores_shifted(qm, qp, cand, shifts, self.offsets, self.mz,
                                           self.inten, cfg.mz_tol, cfg.int_floor, cfg.max_peaks,
                                           cfg.int_power, cfg.entropy_weight, 0)
            for c, s in zip(codes, scores):
                c = int(c)
                if s > best.get(c, -1.0):
                    best[c] = float(s)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        return ranked[:top_n]

    # -- molecule-level helpers --------------------------------------------
    @staticmethod
    def molecule_target(neutral_masses: Sequence[float]) -> float:
        vals = [m for m in neutral_masses if np.isfinite(m)]
        return float(np.median(vals)) if vals else float("nan")

    @staticmethod
    def fused_spectrum(spectra: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        return merge_spectra(spectra)
