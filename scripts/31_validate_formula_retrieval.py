"""Test whether fragment formula evidence can recover candidates beyond a mass shortlist."""
from __future__ import annotations

import argparse
import json
import sys
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.chemistry import formula_mass, metric_key
from casmi.formula_evidence import ADDUCT_SHIFT, FEATURES, formula_features
from casmi.fragment_evidence import score_candidates


Scan = namedtuple("Scan", "adduct precursor_mz ms2_mzs ms2_normalized_intensities")
canonical_key = lru_cache(maxsize=40_000)(metric_key)
POLICIES = ("tight_mass", "wide_mass", "formula", "mass_plus_formula")


def select_queries(path, sources, max_per_source, seed):
    parquet = pq.ParquetFile(path)
    fields = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz"]
    metadata = parquet.read(columns=fields).to_pandas()
    labeled = metadata.inchikey14.notna() & metadata.normalized_smiles.notna() & metadata.molecular_formula.notna()
    identity = fields[1:4]
    structures = metadata.loc[labeled, identity].drop_duplicates("inchikey14").copy()
    masses_by_formula = {f: formula_mass(f) for f in structures.molecular_formula.unique()}
    structures["mass"] = structures.molecular_formula.map(masses_by_formula)
    structures = structures.loc[np.isfinite(structures.mass)].sort_values("mass", kind="stable")
    masses = structures.mass.to_numpy()
    tiebreak = pd.util.hash_pandas_object(structures.inchikey14, index=False).to_numpy()
    catalog = list(structures[identity].itertuples(index=False, name=None))
    selections = []
    rng = np.random.default_rng(seed)
    for source in sources:
        rows = metadata.loc[labeled & metadata.ingest_lib.eq(source) & metadata.adduct.isin(ADDUCT_SHIFT)]
        rows = rows.loc[np.isfinite(rows.precursor_mz) & (rows.precursor_mz > 0)]
        groups = rows.groupby("inchikey14", sort=True)
        if not len(groups):
            raise ValueError(f"No valid queries in {source}")
        for raw_key in sorted(rng.choice(list(groups.indices), size=min(max_per_source, len(groups)), replace=False)):
            group = groups.get_group(raw_key)
            scan_rows = group.iloc[np.linspace(0, len(group) - 1, min(len(group), 6), dtype=int)]
            adjusted_mass = scan_rows.precursor_mz - scan_rows.adduct.map(ADDUCT_SHIFT)
            center = float(adjusted_mass.median())
            radius = center * 30e-6
            lo, hi = masses.searchsorted([center - radius, center + radius])
            error_ppm = np.abs(masses[lo:hi] / center - 1) * 1e6
            indices = np.lexsort((tiebreak[lo:hi], error_ppm))[:512]
            candidates = [(*catalog[lo + i], float(error_ppm[i])) for i in indices]
            true = scan_rows.iloc[0]
            selections.append((source, str(raw_key), true.normalized_smiles, true.molecular_formula,
                               center, candidates, list(scan_rows[["adduct", "precursor_mz"]].itertuples())))
        print(f"[data] selected {min(max_per_source, len(groups))} {source} identities", flush=True)
    selected = {r.Index for *_, rows in selections for r in rows}
    del metadata, structures, catalog
    spectra = {}
    start = 0
    for batch in parquet.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"], batch_size=32768):
        local_rows = [i for i in range(len(batch)) if start + i in selected]
        if local_rows:
            for i, (mz, inten) in zip(local_rows, zip(*batch.take(local_rows).columns)):
                spectra[start + i] = (mz.as_py(), inten.as_py())
        start += len(batch)
        if start % 500_000 < 32768:
            print(f"[peaks] streamed {start:,}/{parquet.metadata.num_rows:,}", flush=True)
    return [
        (source, key, truth, formula, center, candidates,
         [Scan(r.adduct, r.precursor_mz, *spectra[r.Index]) for r in rows])
        for source, key, truth, formula, center, candidates, rows in selections
    ], masses_by_formula


def describe(query, masses_by_formula):
    source, raw_key, truth, truth_formula, center, candidates, scans = query
    truth_key = canonical_key(truth) or raw_key
    groups = {}
    for raw, smiles, formula, ppm in candidates:
        groups.setdefault(formula, []).append((raw, smiles, ppm))
    formulas = list(groups)
    counts = np.array([len(groups[f]) for f in formulas])
    masses = np.array([masses_by_formula[f] for f in formulas])
    features = formula_features(formulas, masses, counts, scans, center)
    return source, truth_key, truth_formula, formulas, features


def fit_pairwise(rows, columns):
    comparisons = []
    query_weights = []
    for _, _, truth, formulas, features in rows:
        if len(formulas) < 2 or truth not in formulas:
            continue
        i = formulas.index(truth)
        diff = features[i, columns] - np.delete(features[:, columns], i, axis=0)
        comparisons.append(diff)
        query_weights.append(np.full(len(diff), 1 / len(diff)))
    if len(comparisons) < 20:
        raise ValueError(f"Only {len(comparisons)} labeled multi-formula comparisons")
    x = np.vstack(comparisons)
    w = np.concatenate(query_weights)
    scale = np.maximum(np.sqrt(np.average(x ** 2, weights=w, axis=0)), 0.02)
    x /= scale
    labels = np.r_[np.ones(len(x)), np.zeros(len(x))]
    model = LogisticRegression(max_iter=400, C=0.3, fit_intercept=False)
    model.fit(np.vstack((x, -x)), labels, sample_weight=np.tile(w, 2))
    return model.coef_[0] / scale


def tie_rank(scores, i, cutoff=None):
    if i < 0:
        return 0.0, 0.0
    scores = np.round(scores, 10)
    first = 1 + int((scores > scores[i]).sum())
    last = first + int((scores == scores[i]).sum()) - 1
    hits = last - first + 1
    upper = min(last, cutoff) if cutoff else last
    return float(first == 1) / hits, sum(1 / k for k in range(first, upper + 1)) / hits


def select_candidates(candidates, formulas, scores, budget):
    formula_scores = dict(zip(formulas, scores))
    counts = {}
    formula_priority = []
    for rank, (_, _, formula, _) in enumerate(candidates):
        count = counts.get(formula, 0)
        counts[formula] = count + 1
        priority = formula_scores[formula] - np.log1p(count)
        formula_priority.append((-priority, rank))
    formula_order = [rank for _, rank in sorted(formula_priority)]
    reserved = list(range(min(budget * 3 // 4, len(candidates))))
    seen = set(reserved)
    mixed = reserved + [i for i in formula_order if i not in seen]
    return {
        "tight_mass": [i for i, c in enumerate(candidates[:budget]) if c[3] <= 10],
        "wide_mass": list(range(min(budget, len(candidates)))),
        "formula": formula_order[:budget],
        "mass_plus_formula": mixed[:budget],
    }


def evaluate(job):
    query, description, mass_scores, formula_scores, budget = job
    source, raw_truth, _, _, center, candidates, scans = query
    _, truth_key, true_formula, formulas, _ = description
    score_idx = formulas.index(true_formula) if true_formula in formulas else -1
    mass_top1, mass_rr = tie_rank(mass_scores, score_idx)
    formula_top1, formula_rr = tie_rank(formula_scores, score_idx)
    windows = select_candidates(candidates, formulas, formula_scores, budget)
    union = sorted({i for window in windows.values() for i in window})
    smiles = [candidates[i][1] for i in union]
    features, valid, _ = score_candidates(smiles, scans) if smiles else (None, [], 0)
    fragment = {i: (features[j, 2] if ok else 0.0) for j, (i, ok) in enumerate(zip(union, valid))}
    scored_id = {i: (canonical_key(candidates[i][1]) or candidates[i][0]) for i in union}
    row = {"source": source, "raw_key": raw_truth, "identity": truth_key,
           "candidate_count": len(candidates), "formula_count": len(formulas),
           "truth_formula_present": score_idx >= 0,
           "mass_formula_top1": mass_top1, "mass_formula_rr": mass_rr,
           "fragment_formula_top1": formula_top1, "fragment_formula_rr": formula_rr}
    for method, selected in windows.items():
        by_identity = {}
        for i in selected:
            by_identity.setdefault(scored_id[i], i)
        distinct = list(by_identity.values())
        keys = [scored_id[i] for i in distinct]
        index = keys.index(truth_key) if truth_key in keys else -1
        row[f"{method}_recall"] = int(index >= 0)
        # The graph fragment scorer is frozen across all retrieval policies.
        top1, rr = tie_rank(np.array([fragment[i] for i in distinct]), index, 25)
        row[f"{method}_rr"] = rr
        row[f"{method}_top1"] = top1
    return row


def comparison(frame, left, right, rng):
    delta = frame[left].to_numpy(dtype=float) - frame[right].to_numpy(dtype=float)
    idx = rng.integers(len(delta), size=(5000, len(delta)))
    return {"delta": float(delta.mean()), "ci95": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["enveda-np-examples", "enveda-180", "gnps", "riken"])
    parser.add_argument("--queries-per-source", type=int, default=300)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=261119)
    args = parser.parse_args()
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    queries, masses_by_formula = select_queries(args.train, args.sources, args.queries_per_source, args.seed)
    descriptions = [describe(query, masses_by_formula) for query in queries]
    mass_columns = [0, 1, 2]
    formula_columns = list(range(len(FEATURES)))
    records = []
    report = {"rdkit": rdBase.rdkitVersion, "budget": args.budget, "seed": args.seed,
              "train_bytes": args.train.stat().st_size, "by_source": {}}
    rng = np.random.default_rng(args.seed)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for source in args.sources:
            # Use one query per official metric identity in each source.
            held = {}
            training = {}
            for i, desc in enumerate(descriptions):
                (held if desc[0] == source else training).setdefault(desc[1], i)
            fit = [descriptions[i] for key, i in training.items() if key not in held]
            control_weights = fit_pairwise(fit, mass_columns)
            formula_weights = fit_pairwise(fit, formula_columns)
            jobs = [(queries[i], descriptions[i], descriptions[i][-1][:, mass_columns] @ control_weights,
                     descriptions[i][-1] @ formula_weights, args.budget) for i in held.values()]
            rows = []
            for i, row in enumerate(executor.map(evaluate, jobs, chunksize=4), 1):
                rows.append(row)
                if i % 50 == 0 or i == len(jobs):
                    print(f"[rank] {source}: {i}/{len(jobs)}", flush=True)
            frame = pd.DataFrame(rows)
            numeric = frame.select_dtypes(include=["number", "bool"]).mean().to_dict()
            report["by_source"][source] = {
                "queries": len(frame), "fit_identities": len(fit),
                "formula_model_weights": dict(zip(FEATURES, formula_weights.tolist())),
                "metrics": numeric,
                "paired": {f"{a}_vs_{b}": comparison(frame, a, b, rng) for a, b in (
                    ("fragment_formula_top1", "mass_formula_top1"),
                    ("wide_mass_recall", "tight_mass_recall"),
                    ("formula_recall", "wide_mass_recall"),
                    ("formula_rr", "wide_mass_rr"),
                    ("mass_plus_formula_recall", "wide_mass_recall"),
                    ("mass_plus_formula_rr", "wide_mass_rr"),
                )},
            }
            records.extend(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "formula_retrieval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(args.out / "formula_retrieval_queries.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
