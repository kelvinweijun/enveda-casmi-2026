"""Compare calibrated fragment evidence with peak coverage on held-out libraries."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi.chemistry import formula_mass, metric_key
from casmi.fragment_evidence import FEATURES, PATHWAY_FEATURES, SUPPORTED_ADDUCTS, score_candidates


canonical_key = lru_cache(maxsize=100_000)(metric_key)


def read_queries(path, sources, count, depth, seed, include_pathways):
    parquet = pq.ParquetFile(path)
    meta = parquet.read(columns=["ingest_lib", "inchikey14", "normalized_smiles",
                                 "molecular_formula", "adduct", "precursor_mz", "collision_energy_ev"]).to_pandas()
    bank_sizes = meta.ingest_lib.value_counts().to_dict()
    missing = set(sources) - set(bank_sizes)
    if missing:
        raise ValueError(f"Unknown sources {sorted(missing)}. Available: {bank_sizes}")
    valid = meta.inchikey14.notna() & meta.normalized_smiles.notna()
    structures = (meta.loc[valid, ["inchikey14", "normalized_smiles", "molecular_formula"]]
                  .drop_duplicates("inchikey14").reset_index(drop=True))
    masses = structures.molecular_formula.map(formula_mass).to_numpy()
    order = np.argsort(masses, kind="stable")
    masses = masses[order]
    structures = structures.iloc[order].reset_index(drop=True)
    chosen = {}
    rng = np.random.default_rng(seed)
    for source in sources:
        pool = meta.loc[valid & meta.ingest_lib.eq(source) & meta.adduct.isin(SUPPORTED_ADDUCTS)]
        groups = pool.groupby("inchikey14", sort=True)
        selected = sorted(rng.choice(list(groups.indices), size=min(count, len(groups)), replace=False))
        for raw in selected:
            # Spread the capped collection across acquisition rows.
            subset = groups.get_group(raw)
            ix = np.linspace(0, len(subset) - 1, min(len(subset), 6), dtype=int)
            subset = subset.iloc[ix]
            neutral = subset.precursor_mz.to_numpy(dtype=float) - subset.adduct.map(SUPPORTED_ADDUCTS).to_numpy()
            if not np.isfinite(neutral).any():
                continue
            center = float(np.nanmedian(neutral))
            radius = center * 10e-6
            left, right = masses.searchsorted([center - radius, center + radius])
            window = structures.iloc[left:right]
            if len(window) < 2:
                continue
            # Stable tie break on a seeded hash, independent of source and labels.
            tie = pd.util.hash_pandas_object(window.inchikey14, index=False).to_numpy()
            ppm = (masses[left:right] / center - 1) * 1e6
            positions = np.lexsort((tie, np.round(np.abs(ppm), 6)))[:depth]
            scan_meta = list(subset[["adduct", "precursor_mz", "collision_energy_ev"]].itertuples())
            candidates = list(zip(window.normalized_smiles.iloc[positions], ppm[positions]))
            chosen[source, str(raw)] = (str(subset.normalized_smiles.iloc[0]), candidates, scan_meta)
        print(f"[select] {source}: sampled {len(selected)} identities, "
              f"{sum(s == source for s, _ in chosen)} with a multi-candidate mass window", flush=True)
    del meta, structures

    positions = {row.Index for _, _, rows in chosen.values() for row in rows}
    peak_data = {}
    start = 0
    for batch in parquet.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"],
                                      batch_size=32768):
        stop = start + len(batch)
        indices = [i - start for i in range(start, stop) if i in positions]
        if indices:
            mz, intensity = batch.take(indices).columns
            for i, m, v in zip(indices, mz, intensity):
                peak_data[start + i] = (m.as_py(), v.as_py())
        start = stop
        if start % 500000 < 32768:
            print(f"[peaks] {start:,}/{parquet.metadata.num_rows:,} rows", flush=True)
    return [(source, raw, truth, cand, [
        (r.adduct, r.precursor_mz, r.collision_energy_ev, *peak_data[r.Index]) for r in rows
    ], include_pathways) for (source, raw), (truth, cand, rows) in chosen.items()]


def extract(job):
    from collections import namedtuple

    scan = namedtuple("Scan", "adduct precursor_mz collision_energy_ev ms2_mzs ms2_normalized_intensities")
    source, raw, truth, candidates, rows, include_pathways = job
    key = canonical_key(truth)
    if key is None:
        return None
    dedup = {}
    for smiles, ppm in candidates:
        candidate_key = canonical_key(smiles)
        if candidate_key:
            dedup.setdefault(candidate_key, (smiles, ppm))
    if len(dedup) < 2:
        return None
    candidate_keys = list(dedup)
    smiles, ppm = zip(*dedup.values())
    feature_matrix, valid, n_spectra = score_candidates(
        smiles, [scan(*row) for row in rows], include_pathways=include_pathways)
    ppm = -np.abs(np.asarray(ppm, dtype=float)) / 10
    x = np.column_stack((feature_matrix, ppm, valid.astype(float)))
    true_index = candidate_keys.index(key) if key in dedup else -1
    return source, raw, key, true_index, n_spectra, x


def fit_listwise(rows, columns):
    training = [r for r in rows if r[3] >= 0 and r[4] > 0]
    if len(training) < 20:
        raise ValueError(f"Too few usable training queries: {len(training)}")
    n = max(len(r[-1]) for r in training)
    dim = len(columns)
    features = np.zeros((len(training), n, dim))
    keep = np.zeros((len(training), n), dtype=bool)
    labels = []
    for i, (_, _, _, truth, _, x) in enumerate(training):
        x = x[:, columns]
        features[i, :len(x)] = x - x.mean(axis=0)
        keep[i, :len(x)] = True
        labels.append(truth)
    scale = np.maximum(features[keep].std(axis=0), 0.02)
    features /= scale
    truth = features[np.arange(len(training)), labels]

    def objective(weights):
        scores = np.where(keep, features @ weights, -np.inf)
        normalization = logsumexp(scores, axis=1)
        probabilities = np.exp(scores - normalization[:, None])
        value = (normalization - truth @ weights).mean() + 0.05 * (weights @ weights)
        gradient = ((probabilities[..., None] * features).sum(axis=1) - truth).mean(axis=0)
        return value, gradient + 0.1 * weights

    solution = minimize(objective, np.zeros(dim), jac=True, method="L-BFGS-B")
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f"Listwise fit failed: {solution.message}")
    return solution.x / scale, len(training)


def rr(values, truth):
    if truth < 0:
        return 0.0, 0.0
    scores = np.round(values, 10)
    first = 1 + int((scores > scores[truth]).sum())
    last = first + int((scores == scores[truth]).sum()) - 1
    denominator = last - first + 1
    return sum(1 / rank for rank in range(first, min(last, 25) + 1)) / denominator, float(first == 1) / denominator


def summarize(frame, methods, seed):
    rng = np.random.default_rng(seed)
    result = {}
    sample = rng.integers(len(frame), size=(5000, len(frame)))
    control = frame.coverage_rr.to_numpy()
    for method in methods:
        delta = frame[f"{method}_rr"].to_numpy() - control
        result[method] = {
            "mrr_at_25": float(frame[f"{method}_rr"].mean()),
            "top1": float(frame[f"{method}_top1"].mean()),
            "delta_vs_coverage": float(delta.mean()),
            "paired_95_ci": np.quantile(delta[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum()),
        }
        if method == "listwise":
            incremental = frame.listwise_rr.to_numpy() - frame.calibrated_coverage_rr.to_numpy()
            result[method]["delta_vs_calibrated_coverage"] = float(incremental.mean())
            result[method]["paired_95_ci_vs_calibrated_coverage"] = np.quantile(
                incremental[sample].mean(axis=1), [0.025, 0.975]).tolist()
        if method == "energy_pathways":
            incremental = frame.energy_pathways_rr.to_numpy() - frame.listwise_rr.to_numpy()
            result[method]["delta_vs_listwise"] = float(incremental.mean())
            result[method]["paired_95_ci_vs_listwise"] = np.quantile(
                incremental[sample].mean(axis=1), [0.025, 0.975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["enveda-np-examples", "enveda-180", "gnps", "riken"])
    parser.add_argument("--queries-per-source", type=int, default=320)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=261118)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-pathways", action="store_true")
    args = parser.parse_args()
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    jobs = read_queries(args.train, args.sources, args.queries_per_source,
                        args.depth, args.seed, args.include_pathways)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, row in enumerate(executor.map(extract, jobs, chunksize=4), 1):
            if row is not None:
                rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"[fragments] {i}/{len(jobs)} windows scored", flush=True)
    methods = ["mass", "coverage", "tight", "plausible", "distinctive", "calibrated_coverage", "listwise"]
    if args.include_pathways:
        methods.append("energy_pathways")
    records = []
    sources = {r[0] for r in rows}
    report = {"rdkit": rdBase.rdkitVersion, "train_bytes": os.path.getsize(args.train),
              "depth": args.depth, "seed": args.seed, "by_source": {}}
    pathway_names = PATHWAY_FEATURES if args.include_pathways else ()
    feature_names = (*FEATURES, *pathway_names, "mass", "supported_graph")
    all_columns = list(range(len(feature_names)))
    base_columns = list(range(len(FEATURES))) + all_columns[-2:]
    control_columns = [0] + all_columns[-2:]
    for source in sorted(sources):
        held_out = list({r[2]: r for r in rows if r[0] == source}.values())
        held_keys = {r[2] for r in held_out}
        training = list({r[2]: r for r in rows if r[0] != source and r[2] not in held_keys}.values())
        weights, train_count = fit_listwise(training, base_columns)
        control_weights, _ = fit_listwise(training, control_columns)
        if args.include_pathways:
            pathway_weights, _ = fit_listwise(training, all_columns)
        fold = []
        for _, raw, key, truth, n_spectra, x in held_out:
            scores = [x[:, -2], x[:, 0], x[:, 1], x[:, 2], x[:, 3],
                      x[:, control_columns] @ control_weights, x[:, base_columns] @ weights]
            if args.include_pathways:
                scores.append(x @ pathway_weights)
            row = {"source": source, "raw_identity": raw, "identity": key,
                   "candidate_count": len(x), "truth_in_window": truth >= 0, "spectra": n_spectra}
            for method, values in zip(methods, scores):
                row[f"{method}_rr"], row[f"{method}_top1"] = rr(values, truth)
            fold.append(row)
        frame = pd.DataFrame(fold)
        report["by_source"][source] = {
            "queries": len(frame), "candidate_recall": float(frame.truth_in_window.mean()),
            "scans_available": int((frame.spectra > 0).sum()), "training_queries": train_count,
            "weights": {feature_names[i]: float(w) for i, w in zip(base_columns, weights)},
            "metrics": summarize(frame, methods, args.seed),
        }
        if args.include_pathways:
            report["by_source"][source]["pathway_weights"] = dict(zip(feature_names, pathway_weights.tolist()))
        records.extend(fold)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out / "fragment_evidence_queries.csv", index=False)
    (args.out / "fragment_evidence_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
