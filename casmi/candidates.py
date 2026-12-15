"""Candidate pool: the closed set of structures the ranker may choose from.

The meta pool is ~710k structures (275k training structures + 462k COCONUT 2.0).
A *bigger* pool is not automatically better: extra structures are decoys that
dilute the ranker, and the public notebook "A Bigger Candidate Pool Lowered My
Score" documents exactly that.  Curated NP databases added no coverage beyond
PubChem U COCONUT for the molecules that were actually missing.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .chemistry import exact_mass, metric_key
from .config import Config


def _fp_init(nbits: int, use_maccs: bool) -> None:
    """Per-process RDKit generators (spawn-safe: no closures cross the wire)."""
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _FP["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    _FP["nbits"] = nbits
    _FP["maccs"] = use_maccs


_FP: Dict[str, object] = {}


def _fp_one(item):
    idx, smiles_str = item
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles_str) if smiles_str else None
    if mol is None:
        return idx, None, None, None
    bits = _FP["gen"].GetFingerprintAsNumPy(mol).astype(np.uint8)
    if _FP["maccs"]:
        from rdkit.Chem import MACCSkeys

        bits = np.concatenate([bits, np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)])
    try:
        mass = exact_mass(smiles_str)
    except Exception:
        mass = None
    if mass is None:
        return idx, None, None, None
    return idx, bits, mass, None


def _fp_one_key(item):
    idx, bits, mass, _ = _fp_one(item)
    if bits is None:
        return idx, None, None, None
    return idx, bits, mass, metric_key(item[1])


def _fingerprints(smiles: Sequence[str], nbits: int, use_maccs: bool,
                  workers: int = 0, keys: Optional[Sequence[Optional[str]]] = None):
    """Morgan r=2 (+ optional MACCS) fingerprints packed into uint8 rows.

    ``keys`` are the metric keys the caller already knows (training
    structures); passing them skips the ~45 ms tautomer canonicalisation per
    row.  Returns ``(bits, masses, keys, kept_indices)``.
    """
    from multiprocessing import Pool

    from .config import resolve_workers

    work = list(enumerate(smiles))
    fn = _fp_one if keys is not None else _fp_one_key
    workers = resolve_workers(workers) if workers is None or workers <= 0 else workers
    if workers > 1 and len(smiles) > 1000:
        with Pool(workers, initializer=_fp_init, initargs=(nbits, use_maccs)) as pool:
            out = pool.map(fn, work, chunksize=500)
    else:
        _fp_init(nbits, use_maccs)
        out = [fn(w) for w in work]

    good = [r for r in out if r[1] is not None]
    kept = [r[0] for r in good]
    width = nbits + (167 if use_maccs else 0)
    if not good:
        return np.empty((0, width), np.uint8), np.empty(0, np.float64), [], kept
    bits = np.stack([r[1] for r in good]).astype(np.uint8)
    masses = np.array([r[2] for r in good], dtype=np.float64)
    out_keys = [keys[i] if keys is not None else r[3] for r, i in zip(good, kept)]
    return bits, masses, out_keys, kept


class CandidatePool:
    """Mass-sorted candidate structures with pre-computed fingerprints."""

    def __init__(self, bits, masses, keys, smiles, nbits: int):
        order = np.argsort(masses, kind="mergesort")
        self.bits = bits[order]
        self.mass = masses[order]
        self.keys = np.asarray([keys[i] for i in order], dtype=object)
        self.smiles = np.asarray([smiles[i] for i in order], dtype=object)
        self.nbits = nbits
        self.k2i: Dict[str, int] = {k: i for i, k in enumerate(self.keys) if k}

    def without(self, keys) -> "CandidatePool":
        """A view with the given structure keys removed (validation only).

        Used to simulate the out-of-pool regime, where a test molecule is in
        neither the library nor the candidate pool, so the only route to it is
        the PubChem tier.
        """
        drop = set(keys)
        keep = np.asarray([k not in drop for k in self.keys], dtype=bool)
        return CandidatePool(self.bits[keep], self.mass[keep],
                             self.keys[keep], self.smiles[keep], self.nbits)

    @classmethod
    def build(cls, cfg: Config, structures: Optional[pd.DataFrame] = None) -> "CandidatePool":
        from .library import structure_table

        if structures is None:
            structures = structure_table(
                cfg.paths.train,
                cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                workers=cfg.num_threads,
            )
        smiles = list(structures.normalized_smiles.fillna(""))
        keys = list(structures.key)
        bits, masses, keys, kept = _fingerprints(smiles, cfg.pool.fp_bits, cfg.pool.use_maccs,
                                                 workers=cfg.num_threads, keys=keys)
        smiles = [smiles[i] for i in kept]          # align with the fingerprint rows
        keep = [i for i, k in enumerate(keys) if k]
        bits, masses = bits[keep], masses[keep]
        keys = [keys[i] for i in keep]
        smiles_kept = [smiles[i] for i in keep]

        for extra in cfg.pool.external_smiles_files:
            if not extra or not os.path.exists(extra):
                continue
            ext = _load_external(extra)
            eb, em, ek, ekept = _fingerprints(ext, cfg.pool.fp_bits, cfg.pool.use_maccs,
                                              workers=cfg.num_threads)
            ext = [ext[i] for i in ekept]
            known = set(keys)
            ekeep = [i for i, k in enumerate(ek) if k and k not in known]
            if not ekeep:
                continue
            bits = np.concatenate([bits, eb[ekeep]])
            masses = np.concatenate([masses, em[ekeep]])
            keys += [ek[i] for i in ekeep]
            smiles_kept += [ext[i] for i in ekeep]
            print(f"[pool] +{len(ekeep):,} from {os.path.basename(extra)}", flush=True)

        pool = cls(bits, masses, keys, smiles_kept, cfg.pool.fp_bits + (167 if cfg.pool.use_maccs else 0))
        print(f"[pool] {len(pool.mass):,} candidates ready", flush=True)
        return pool

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, bits=self.bits, mass=self.mass,
                            keys=np.asarray(self.keys, dtype=object),
                            smiles=np.asarray(self.smiles, dtype=object),
                            nbits=np.asarray([self.nbits]))

    @classmethod
    def load(cls, path: str) -> "CandidatePool":
        z = np.load(path, allow_pickle=True)
        return cls(z["bits"], z["mass"], list(z["keys"]), list(z["smiles"]), int(z["nbits"][0]))

    def window(self, target: float, ppm: float, cap: Optional[int] = None) -> np.ndarray:
        lo = np.searchsorted(self.mass, target * (1 - ppm / 1e6), "left")
        hi = np.searchsorted(self.mass, target * (1 + ppm / 1e6), "right")
        if cap and hi - lo > cap:
            mid = 0.5 * (lo + hi)
            half = cap // 2
            lo, hi = max(lo, int(mid) - half), min(hi, int(mid) - half + cap)
        return np.arange(lo, hi, dtype=np.int64)

    def fps(self, idx: np.ndarray) -> np.ndarray:
        if idx.size == 0:
            return np.empty((0, self.nbits), np.uint8)
        return np.unpackbits(self.bits[idx], axis=1)[:, : self.nbits]

    def codes_to_smiles(self, idx: Iterable[int]) -> List[str]:
        return [self.smiles[i] for i in idx]


def _load_external(path: str) -> List[str]:
    """Read an external structure file (smiles column, or one SMILES per line)."""
    try:
        if path.endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, nrows=None)
    except Exception:
        with open(path, "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    for column in ("smiles", "SMILES", "canonical_smiles", "normalized_smiles", "isomeric_smiles"):
        if column in df.columns:
            return [s for s in df[column].dropna().astype(str).tolist() if s]
    return []
