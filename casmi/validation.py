"""Identity-disjoint validation: build a pseudo test set out of train.parquet.

Three rules the discussion threads agree on:

1. **Never analyse the visible test file.**  It is a placeholder drawn from
   train; every statistic computed from it is meaningless for the score.
2. **Split on identity, not on rows.**  A row-level hold-out is recognised by
   any model trained on train.parquet and gives numbers near 0.93 that mean
   nothing.
3. **Purge by tautomer key.**  Two training structures can share one metric
   key; if only one of them is held out the other leaks the answer.
4. **Train and score on different hold-outs.**  The ranker trains on rows
   simulated from one key set and is evaluated on a disjoint one, otherwise
   it memorises the evaluation molecules and local MRR means nothing.

Two simulation modes:

``class1``  the held-out structure keeps its *other* spectra in the library,
            so the model has to match across instruments/libraries.
``class2``  every spectrum of the held-out structure is removed from the
            library, so the answer can only come from the candidate pool /
            analog propagation / generation.  This is the ~45% of the test
            that decides the leaderboard.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import Config
from .library import LIB_COLUMNS, SpectralLibrary, structure_table

TEST_COLUMNS = [
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_orig", "collision_energy_ev",
    "collision_energy_orig_units",
]


def _clean_peaks_above_precursor(mz, inten, precursor_mz: float, limit: float = 2.0):
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)
    keep = mz <= precursor_mz + limit
    return mz[keep], inten[keep]


def select_holdout(cfg: Config, structures: Optional[pd.DataFrame] = None,
                   n: Optional[int] = None, seed: Optional[int] = None,
                   exclude: Optional[Iterable[str]] = None) -> List[str]:
    """Metric keys of the molecules that become a pseudo test set.

    ``n`` / ``seed`` default to the evaluation hold-out config; pass different
    values (plus ``exclude``) to draw a second, disjoint set of molecules for
    ranker-row simulation.
    """
    vcfg = cfg.validation
    n = vcfg.n_holdout if n is None else n
    seed = vcfg.seed if seed is None else seed
    blocked = set(exclude or ())
    if structures is None:
        structures = structure_table(cfg.paths.train,
                                     cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                     workers=cfg.num_threads)
    meta = pq.read_table(cfg.paths.train, columns=["ingest_lib", "inchikey14", "adduct"]).to_pandas()
    ok = meta.adduct.isin(_test_adducts())
    if vcfg.mode == "class1":
        ok &= meta.ingest_lib == vcfg.holdout_lib
    candidates = sorted(meta.loc[ok, "inchikey14"].unique())
    ik2key = dict(zip(structures.inchikey14, structures.key))
    rng = np.random.RandomState(seed)

    keys: List[str] = []
    seen: set = set(blocked)
    order = [candidates[i] for i in rng.permutation(len(candidates))]
    for ik in order:
        key = ik2key.get(ik)
        if not key or key in seen:
            continue
        seen.add(key)
        keys.append(key)
        if len(keys) >= n:
            break
    if not keys:
        raise RuntimeError("no hold-out structures matched the selection criteria")
    return keys


def select_holdout_sets(cfg: Config,
                        structures: Optional[pd.DataFrame] = None) -> Tuple[List[str], List[str]]:
    """Disjoint ``(evaluation, simulation)`` hold-out key sets.

    The simulation set trains the ranker; the evaluation set is scored by
    ``07_evaluate.py``.  Using one set for both fits the ranker to the
    evaluation molecules and inflates the local MRR to ~0.97.
    """
    vcfg = cfg.validation
    eval_keys = select_holdout(cfg, structures, n=vcfg.n_holdout, seed=vcfg.seed)
    sim_keys = select_holdout(cfg, structures, n=vcfg.n_sim_holdout,
                              seed=vcfg.sim_seed, exclude=eval_keys)
    overlap = set(eval_keys) & set(sim_keys)
    if overlap:
        raise RuntimeError(f"hold-out sets overlap on {len(overlap)} keys")
    return eval_keys, sim_keys


def _test_adducts() -> List[str]:
    from .chemistry import TEST_ADDUCTS

    return TEST_ADDUCTS


def build_pseudo_test(cfg: Config, holdout_keys: Sequence[str],
                      structures: Optional[pd.DataFrame] = None,
                      prefix: str = "val") -> Tuple[pd.DataFrame, Dict[str, str], set]:
    """Materialise the hold-out molecules as a test.parquet-shaped frame.

    Returns ``(pseudo_test, labels, exclude_positions)`` where
    ``exclude_positions`` are the train rows that must not stay in the library
    for a class-1-like simulation (the class-2 mode additionally purges the
    whole key).  ``prefix`` keeps molecule ids unique when more than one set
    is materialised (``val_0000`` vs ``sim_0000``).
    """
    vcfg = cfg.validation
    if cfg.library.max_spectra:
        raise RuntimeError("validation needs cfg.library.max_spectra = None so row positions align")
    if structures is None:
        structures = structure_table(cfg.paths.train,
                                     cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                     workers=cfg.num_threads)

    # -- pass A: metadata only, global row positions ------------------------
    frame = pq.read_table(cfg.paths.train, columns=[
        "inchikey14", "adduct", "precursor_mz", "num_peaks", "base_peak_intensity",
        "ionization_mode", "instrument_type", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units",
    ]).to_pandas()
    frame["row_pos"] = np.arange(len(frame), dtype=np.int64)

    ik2key = dict(zip(structures.inchikey14, structures.key))
    frame["key"] = frame.inchikey14.map(ik2key)
    wanted = set(holdout_keys)
    hold = frame[frame.key.isin(wanted) & frame.adduct.isin(_test_adducts())].copy()
    if hold.empty:
        hold = frame[frame.key.isin(wanted)].copy()
    hold = hold.sort_values(["key", "num_peaks"], ascending=[True, False])

    wanted_rows: List[Dict[str, object]] = []
    labels: Dict[str, str] = {}
    for i, (key, sub) in enumerate(hold.groupby("key", sort=True)):
        sub = sub.head(vcfg.max_spectra_per_molecule)
        if sub.empty:
            continue
        molecule_id = f"{prefix}_{i:04d}"
        labels[molecule_id] = key
        for row in sub.itertuples():
            wanted_rows.append({"molecule_id": molecule_id, "row": row})
    if not wanted_rows:
        raise RuntimeError("hold-out produced no usable spectra")

    # -- pass B: stream ms2, keep only the selected rows --------------------
    positions = {int(w["row"].row_pos): j for j, w in enumerate(wanted_rows)}
    peaks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    pf = pq.ParquetFile(cfg.paths.train)
    start = 0
    for batch in pf.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"],
                                 batch_size=32768):
        view = batch.to_pandas()
        mzs = view.ms2_mzs.to_numpy()
        ints = view.ms2_normalized_intensities.to_numpy()
        for i in range(len(view)):
            j = positions.get(start + i)
            if j is None:
                continue
            row = wanted_rows[j]["row"]
            peaks[start + i] = _clean_peaks_above_precursor(
                mzs[i], ints[i], float(row.precursor_mz))
        start += len(view)
        del view, mzs, ints

    pieces = []
    exclude: set = set()
    counts: Dict[str, int] = {}
    for w in wanted_rows:
        row = w["row"]
        pos = int(row.row_pos)
        got = peaks.get(pos)
        if got is None or len(got[0]) == 0 or float(np.max(got[1])) <= 0:
            continue
        molecule_id = str(w["molecule_id"])
        n = counts.get(molecule_id, 0)
        counts[molecule_id] = n + 1
        exclude.add(pos)
        mz, inten = got
        pieces.append({
            "spectrum_id": f"{molecule_id}_{n}",
            "molecule_id": molecule_id,
            "ms2_mzs": mz.tolist(),
            "ms2_normalized_intensities": (np.asarray(inten) / np.max(inten)).tolist(),
            "base_peak_intensity": getattr(row, "base_peak_intensity", np.nan),
            "adduct": row.adduct,
            "ionization_mode": getattr(row, "ionization_mode", None) or "positive",
            "instrument_type": getattr(row, "instrument_type", None) or "timsTOF",
            "precursor_mz": float(row.precursor_mz),
            "collision_energy_orig": getattr(row, "collision_energy_orig", None),
            "collision_energy_ev": getattr(row, "collision_energy_ev", None),
            "collision_energy_orig_units": getattr(row, "collision_energy_orig_units", None),
        })
    labels = {m: k for m, k in labels.items() if m in counts}

    if not pieces:
        raise RuntimeError("hold-out produced no usable spectra")
    test_df = pd.DataFrame(pieces)[TEST_COLUMNS]
    print(f"[validation] {prefix} pseudo test: {len(test_df)} spectra / {len(labels)} molecules "
          f"(mode={vcfg.mode})", flush=True)
    return test_df, labels, exclude


def build_library_for_validation(cfg: Config, holdout_keys: Sequence[str],
                                 exclude_positions: Iterable[int],
                                 structures: Optional[pd.DataFrame] = None) -> SpectralLibrary:
    if structures is None:
        structures = structure_table(cfg.paths.train,
                                     cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                     workers=cfg.num_threads)
    lib = SpectralLibrary.build(cfg, structures=structures,
                                exclude_positions=set(exclude_positions))
    if cfg.validation.mode == "class2":
        lib = lib.purge(holdout_keys)
        print(f"[validation] purged every spectrum of {len(holdout_keys)} hold-out keys", flush=True)
    return lib
