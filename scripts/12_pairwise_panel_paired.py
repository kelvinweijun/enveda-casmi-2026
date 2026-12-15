"""Paired uncertainty analysis for the completed pairwise FPNet panel run."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from casmi.config import Config
from casmi.fpnet import FPNetRunner, fingerprint_packed


def metric_ranks(rows_by_key, formula_by_key, formula_groups, packed_by_key,
                 runner, nbits):
    ranks = {}
    for key, rows in rows_by_key.items():
        formula = formula_by_key.get(key)
        candidates = sorted(k for k in formula_groups.get(str(formula), ())
                            if k in packed_by_key)
        if key not in candidates or len(candidates) < 2:
            continue
        query = runner.logits(rows)
        if query is None:
            continue
        bits = np.unpackbits(np.stack([packed_by_key[k] for k in candidates]),
                             axis=1, count=nbits).astype(np.float32)
        scores = bits @ query
        true_i = candidates.index(key)
        truth = scores[true_i]
        rank = 1 + int(np.sum(scores > truth + 1e-9))
        rank += int(np.sum(np.isclose(scores[:true_i], truth, rtol=0.0, atol=1e-9)))
        ranks[key] = rank
    return ranks


def main() -> None:
    train_path = os.path.join(ROOT, "train.parquet")
    struct_path = os.path.join(ROOT, "artifacts", "structures.parquet")
    ckpt_dir = os.path.join(ROOT, "pulled_pairwise_v4", "pairwise-results")
    structures = pd.read_parquet(struct_path, columns=[
        "inchikey14", "key", "normalized_smiles", "molecular_formula"
    ])
    ik_to_key = dict(zip(structures.inchikey14, structures.key))
    key_to_smiles = dict(zip(structures.key, structures.normalized_smiles))
    formula_by_key = dict(zip(structures.key, structures.molecular_formula))
    groups = defaultdict(set)
    for key, formula in formula_by_key.items():
        if key and formula and key_to_smiles.get(key):
            groups[str(formula)].add(key)
    formula_groups = {f: sorted(keys) for f, keys in groups.items()}

    pf = pq.ParquetFile(train_path)
    meta = pf.read_row_group(20, columns=[
        "inchikey14", "precursor_mz", "adduct", "instrument_type",
        "ionization_mode", "collision_energy_ev", "ingest_lib",
    ]).to_pandas()
    meta["key"] = meta.inchikey14.map(ik_to_key)
    meta = meta[(meta.ingest_lib == "enveda-np-examples") & meta.key.notna()]
    val = meta.groupby("key", sort=False, group_keys=False).head(4).copy()
    peaks = pf.read_row_group(20, columns=["ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    rows_by_key = defaultdict(list)
    for ix, row in val.iterrows():
        rows_by_key[row.key].append({
            "ms2_mzs": peaks.ms2_mzs.iloc[ix],
            "ms2_normalized_intensities": peaks.ms2_normalized_intensities.iloc[ix],
            "precursor_mz": float(row.precursor_mz),
            "adduct": row.adduct,
            "instrument_type": row.instrument_type,
            "ionization_mode": row.ionization_mode,
            "collision_energy_ev": row.collision_energy_ev,
        })

    eval_keys = sorted(rows_by_key)
    panel_candidate_keys = sorted({
        candidate for key in eval_keys
        for candidate in formula_groups.get(str(formula_by_key.get(key)), ())
    })
    packed = fingerprint_packed([key_to_smiles.get(k, "") or "" for k in panel_candidate_keys],
                                nbits=2048, workers=4)
    packed_by_key = {k: p for k, p in zip(panel_candidate_keys, packed) if p is not None}
    cfg = Config()
    cfg.fpnet.max_peaks = 96
    bce = FPNetRunner(cfg, [os.path.join(ckpt_dir, "fpnet_bce.pt")])
    pair = FPNetRunner(cfg, [os.path.join(ckpt_dir, "fpnet_same_formula_pairwise.pt")])
    ranks_bce = metric_ranks(rows_by_key, formula_by_key, formula_groups,
                             packed_by_key, bce, 2048)
    ranks_pair = metric_ranks(rows_by_key, formula_by_key, formula_groups,
                              packed_by_key, pair, 2048)
    common = sorted(set(ranks_bce) & set(ranks_pair))
    rb = np.asarray([ranks_bce[k] for k in common], dtype=np.int32)
    rp = np.asarray([ranks_pair[k] for k in common], dtype=np.int32)
    diff = 1.0 / rp - 1.0 / rb
    top_delta = (rp == 1).astype(float) - (rb == 1).astype(float)
    rng = np.random.default_rng(20261025)
    boot = np.empty(20000, dtype=np.float32)
    for i in range(len(boot)):
        ids = rng.integers(0, len(diff), size=len(diff))
        boot[i] = diff[ids].mean()
    report = {
        "n_panel_molecules": int(len(common)),
        "bce_formula_mrr": float(np.mean(1.0 / rb)),
        "pairwise_formula_mrr": float(np.mean(1.0 / rp)),
        "paired_delta_mrr": float(np.mean(diff)),
        "paired_delta_mrr_bootstrap_95ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "pairwise_win_count": int(np.sum(diff > 1e-12)),
        "bce_win_count": int(np.sum(diff < -1e-12)),
        "tie_count": int(np.sum(np.abs(diff) <= 1e-12)),
        "delta_top1": float(np.mean(top_delta)),
        "top1_gained": int(np.sum((rp == 1) & (rb != 1))),
        "top1_lost": int(np.sum((rb == 1) & (rp != 1))),
        "median_rank_bce": float(np.median(rb)),
        "median_rank_pairwise": float(np.median(rp)),
    }
    pd.DataFrame({"key": common, "rank_bce": rb, "rank_pairwise": rp,
                  "rr_delta": diff}).to_csv(os.path.join(ckpt_dir, "paired_panel_ranks.csv"), index=False)
    with open(os.path.join(ckpt_dir, "paired_panel_bootstrap.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
