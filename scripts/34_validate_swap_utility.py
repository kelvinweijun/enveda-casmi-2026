"""Train a model of the leading candidates and score swaps by expected MRR gain."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.fragment_promotion import proposal_evidence


def rr(keys, truth):
    return 1 / (keys.index(truth) + 1) if truth in keys[:25] else 0.0


def load_cases(panel):
    names = ("cands", "cand_keys", "labels", "val_scores_ours")
    candidates, keys, labels, neural = [
        json.loads((panel / (name + ".json")).read_text(encoding="utf-8")) for name in names
    ]
    spectra = pd.read_parquet(panel / "val_test.parquet")
    scan_groups = {str(k): list(g.itertuples(index=False)) for k, g in spectra.groupby("molecule_id")}
    cases = {}
    baseline = {}
    for i, (mid, smiles) in enumerate(candidates.items(), 1):
        truth = labels[mid]
        identities = keys[mid]
        baseline[mid] = rr(identities, truth)
        if len(identities) != len(set(identities)):
            continue
        scores = np.array([neural["scores"].get(mid, {}).get(s, np.nan) for s in smiles])
        if not np.isfinite(scores).all():
            continue
        support, scan_count = proposal_evidence(smiles, scan_groups[mid])
        if support is None:
            continue
        slots, evidence = support
        n = len(slots)
        # One row per option. The last row allows the truth to be any other
        # structure, including a candidate completely absent from the list.
        z = (scores - scores.mean()) / max(float(scores.std()), 1e-6)
        x = np.zeros((n + 1, 8))
        x[:n, 0] = np.log1p(slots)
        x[:n, 1] = z[slots]
        x[:n, 2:5] = evidence[:, :3]
        x[-1, 5] = 1
        x[-1, 6] = np.log1p(n)
        x[-1, 7] = np.log1p(scan_count)
        y = next((j for j, rank in enumerate(slots) if identities[rank] == truth), n)
        scaffold_smiles = smiles[identities.index(truth)] if truth in identities else smiles[0]
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=scaffold_smiles) or truth
        cases[mid] = (x, y, slots, identities, truth, scaffold)
        if i % 60 == 0:
            print(f"[features] {i}/{len(candidates)}", flush=True)
    return baseline, cases


def fit(problems, columns):
    max_options = max(len(x) for x, *_ in problems)
    x_grouped = np.zeros((len(problems), max_options, len(columns)))
    valid = np.zeros(x_grouped.shape[:2], dtype=bool)
    targets = []
    for i, (x, target, *_) in enumerate(problems):
        x = x[:, columns]
        x_grouped[i, :len(x)] = x - x.mean(axis=0)
        valid[i, :len(x)] = True
        targets.append(target)
    scale = np.maximum(x_grouped[valid].std(axis=0), 0.02)
    x_grouped /= scale
    positive = x_grouped[np.arange(len(problems)), targets]

    def loss(weights):
        scores = np.where(valid, x_grouped @ weights, -np.inf)
        normalizer = logsumexp(scores, axis=1)
        probabilities = np.exp(scores - normalizer[:, None])
        gradient = ((probabilities[..., None] * x_grouped).sum(axis=1) - positive).mean(axis=0)
        return (normalizer - positive @ weights).mean() + 0.02 * (weights @ weights), gradient + 0.04 * weights

    result = minimize(loss, np.zeros(len(columns)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Utility fit failed: {result.message}")
    return result.x / scale


def apply(case, columns, weights, gate):
    x, _, slots, identities, truth, _ = case
    p = softmax(x[:, columns] @ weights)
    candidate_gains = (p[1:-1] - p[0]) * (1 - 1 / (slots[1:] + 1))
    challenger = int(candidate_gains.argmax())
    if candidate_gains[challenger] < gate:
        return rr(identities, truth), 1
    changed = list(identities)
    index = int(slots[challenger + 1])
    changed[index], changed[0] = changed[0], changed[index]
    return rr(changed, truth), index + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("tools/_valmist"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    baseline, cases = load_cases(args.panel)
    designs = {
        "rank_neural_utility": ([0, 1, 5, 6, 7], 0.03),
        "fragment_utility": ([0, 1, 2, 3, 4, 5, 6, 7], 0.03),
        "fragment_utility_strict": ([0, 1, 2, 3, 4, 5, 6, 7], 0.08),
    }
    result = {mid: {"baseline_rr": value} for mid, value in baseline.items()}
    ids = np.array(list(cases))
    groups = [cases[mid][-1] for mid in ids]
    for train, test in GroupKFold(n_splits=5).split(ids, groups=groups):
        problems = [cases[mid] for mid in ids[train]]
        for method, (columns, gate) in designs.items():
            weights = fit(problems, columns)
            for mid in ids[test]:
                value, rank = apply(cases[mid], columns, weights, gate)
                result[mid].update({f"{method}_rr": value, f"{method}_rank": rank})
    frame = pd.DataFrame.from_dict(result, orient="index")
    rng = np.random.default_rng(261119)
    idx = rng.integers(len(frame), size=(10_000, len(frame)))
    report = {"molecules": len(frame), "eligible": len(cases), "baseline_mrr": float(frame.baseline_rr.mean()),
              "outside_labels": sum(y == len(slots) for _, y, slots, *_ in cases.values()),
              "methods": {}}
    for method, (_, gate) in designs.items():
        frame[f"{method}_rr"] = frame[f"{method}_rr"].fillna(frame.baseline_rr)
        frame[f"{method}_rank"] = frame[f"{method}_rank"].fillna(1).astype(int)
        delta = (frame[f"{method}_rr"] - frame.baseline_rr).to_numpy()
        control = (frame[f"{method}_rr"] - frame.rank_neural_utility_rr.fillna(frame.baseline_rr)).to_numpy()
        report["methods"][method] = {
            "gate": gate, "mrr": float(frame[f"{method}_rr"].mean()), "delta": float(delta.mean()),
            "ci95": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "delta_vs_rank_neural": float(control.mean()),
            "ci95_vs_rank_neural": np.quantile(control[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "swaps": int((frame[f"{method}_rank"] > 1).sum()),
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    frame.rename_axis("molecule_id").to_csv(args.out / "swap_utility_queries.csv")
    (args.out / "swap_utility_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
