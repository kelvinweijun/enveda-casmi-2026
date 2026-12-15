"""Replay fixed fragment-based top-rank swaps on archived labeled candidate lists."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi.fragment_promotion import chosen_challenger, pair_features, proposal_evidence
from casmi.fragment_evidence import FEATURES, PATHWAY_FEATURES


def reciprocal_rank(keys, truth):
    return next((1 / i for i, key in enumerate(keys[:25], 1) if key == truth), 0.0)


def evaluate_query(smiles, keys, rows, truth):
    methods = ("coverage", "distinctive", "distinctive_guarded")
    original = reciprocal_rank(keys, truth)
    result = {"baseline_rr": original, "eligible": False, "oracle_rr": original, "scans": 0}
    for method in methods:
        result[f"{method}_rank"] = 1
        result[f"{method}_rr"] = original
    data, scans = proposal_evidence(smiles, rows, include_pathways=True)
    if data is None:
        return result, None
    slots, evidence = data
    result.update(eligible=True, scans=scans, oracle_rr=1.0 if any(keys[i] == truth for i in slots) else original)
    for method, column in zip(methods, (0, 3, 3)):
        scores = evidence[:, column]
        choice = int(scores.argmax())
        if scores[choice] <= scores[0] + 1e-10:
            continue
        if method == "distinctive_guarded" and (
            scores[choice] - scores[0] < 0.06
            or evidence[choice, 2] < evidence[0, 2]
            or evidence[choice, 6] <= evidence[0, 6]
        ):
            continue
        index = slots[choice]
        swapped = list(keys)
        swapped[0], swapped[index] = swapped[index], swapped[0]
        result[f"{method}_rank"] = index + 1
        result[f"{method}_rr"] = reciprocal_rank(swapped, truth)
    return result, data


def fit_pair_model(indices, records, features, candidate_ids, truth_by_query, columns):
    x_train, y_train, weights = [], [], []
    for i in indices:
        slots, evidence, scores, _ = features[i]
        mid = records[i]["molecule_id"]
        labels = np.array([candidate_ids[mid][slot] == truth_by_query[mid] for slot in slots])
        observed = labels[1:] != labels[0]
        if not observed.any():
            continue
        x = pair_features(slots, evidence, scores, columns)
        x_train.extend(x[observed])
        y_train.extend(labels[1:][observed])
        weights.extend([1 / observed.sum()] * observed.sum())
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=400))
    model.fit(x_train, y_train, logisticregression__sample_weight=weights)
    return model


def crossfit_swaps(records, features, candidate_ids, truth_by_query):
    """Fit challenger vs. leader on other scaffolds with a frozen decision threshold."""
    pathway_columns = [0, 1, 2] + list(range(len(FEATURES), len(FEATURES) + len(PATHWAY_FEATURES)))
    designs = {"calibrated_rank_and_neural": ([], 0.60, None),
               "calibrated_coverage": ([0], 0.60, None),
               "calibrated_plausible": ([0, 1, 2], 0.60, None),
               "calibrated_plausible_confirmed": ([0, 1, 2], 0.60, 0.01),
               "calibrated_plausible_guarded": ([0, 1, 2], 0.70, 0.035),
               "calibrated_distinctive": (list(range(7)), 0.60, None),
               "calibrated_pathways": (pathway_columns, 0.60, None),
               "calibrated_pathways_guarded": (pathway_columns, 0.70, 0.035)}
    for record in records:
        for name in designs:
            record[f"{name}_rank"] = 1
            record[f"{name}_rr"] = record["baseline_rr"]
    eligible = np.array(sorted(features))
    groups = np.array([features[i][3] for i in eligible])
    for train, validation in GroupKFold(n_splits=5).split(eligible, groups=groups):
        for method, (columns, threshold, min_delta) in designs.items():
            model = fit_pair_model(eligible[train], records, features, candidate_ids, truth_by_query, columns)
            for i in eligible[validation]:
                slots, evidence, scores, _ = features[i]
                probs = model.predict_proba(pair_features(slots, evidence, scores, columns))[:, 1]
                best = chosen_challenger(probs, evidence, threshold, min_delta)
                if best is None:
                    continue
                slot = int(slots[best + 1])
                mid = records[i]["molecule_id"]
                keys = list(candidate_ids[mid])
                keys[0], keys[slot] = keys[slot], keys[0]
                records[i][f"{method}_rank"] = slot + 1
                records[i][f"{method}_rr"] = reciprocal_rank(keys, truth_by_query[mid])
    # Persist explicit coefficients for a blind compatibility replay.
    models = {}
    for method, (columns, threshold, min_delta) in designs.items():
        model = fit_pair_model(eligible, records, features, candidate_ids, truth_by_query, columns)
        scaler, clf = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        weights = clf.coef_[0] / scaler.scale_
        models[method] = {"columns": columns, "weights": weights.tolist(),
                          "intercept": float(clf.intercept_[0] - scaler.mean_ @ weights),
                          "threshold": threshold, "min_plausible_delta": min_delta}
    return {"models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "tools/_valmist")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    candidates = json.loads((args.panel / "cands.json").read_text(encoding="utf-8"))
    identities = json.loads((args.panel / "cand_keys.json").read_text(encoding="utf-8"))
    labels = json.loads((args.panel / "labels.json").read_text(encoding="utf-8"))
    scores = json.loads((args.panel / "val_scores_ours.json").read_text(encoding="utf-8"))["scores"]
    scans = pd.read_parquet(args.panel / "val_test.parquet")
    groups = {str(key): list(rows.itertuples(index=False))
              for key, rows in scans.groupby("molecule_id", sort=False)}
    if not (set(candidates) == set(identities) == set(labels) == set(groups)):
        raise ValueError("Candidate lists, labels and spectra must cover the same molecules")
    records = []
    features = {}
    duplicate_lists = 0
    for i, (key, candidate_list) in enumerate(candidates.items(), 1):
        keys = identities[key]
        if len(candidate_list) != len(keys):
            raise ValueError(f"Candidate strings and identities are misaligned for {key}")
        # Preserve the original ranks for this archived control. Duplicate
        # identities invalidate a candidate-frequency comparison for that row.
        duplications = len(keys) != len(set(keys))
        duplicate_lists += duplications
        result, data = evaluate_query(candidate_list, keys, [] if duplications else groups[key], labels[key])
        records.append({"molecule_id": key, **result})
        if data is not None:
            slots, evidence = data
            val_scores = np.array([scores.get(key, {}).get(candidate, np.nan) for candidate in candidate_list])
            if np.isfinite(val_scores).all():
                scaffold_smiles = candidate_list[keys.index(labels[key])] if labels[key] in keys else candidate_list[0]
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=scaffold_smiles)
                features[i - 1] = slots, evidence, val_scores, scaffold or labels[key]
        if i % 60 == 0:
            print(f"[replay] {i}/{len(candidates)} molecules", flush=True)
    models = crossfit_swaps(records, features, identities, labels)
    frame = pd.DataFrame(records)
    baseline = frame.baseline_rr.to_numpy()
    rng = np.random.default_rng(261118)
    ix = rng.integers(len(frame), size=(10000, len(frame)))
    report = {"molecules": len(frame), "eligible": int(frame.eligible.sum()), "duplicate_lists": duplicate_lists,
              "calibration_eligible": len(features),
              "baseline_mrr": float(baseline.mean()), "oracle_mrr": float(frame.oracle_rr.mean()), "methods": {}}
    for method in ("coverage", "distinctive", "distinctive_guarded",
                   "calibrated_rank_and_neural", "calibrated_coverage",
                   "calibrated_plausible", "calibrated_plausible_confirmed",
                   "calibrated_plausible_guarded", "calibrated_distinctive",
                   "calibrated_pathways", "calibrated_pathways_guarded"):
        rr = frame[f"{method}_rr"].to_numpy()
        delta = rr - baseline
        report["methods"][method] = {
            "mrr": float(rr.mean()), "delta": float(delta.mean()),
            "ci95": np.quantile(delta[ix].mean(axis=1), [0.025, 0.975]).tolist(),
            "swaps": int((frame[f"{method}_rank"] > 1).sum()),
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
        }
        if method in ("calibrated_distinctive", "calibrated_plausible",
                      "calibrated_plausible_confirmed", "calibrated_plausible_guarded"):
            controls = ("calibrated_rank_and_neural", "calibrated_coverage")
        elif method == "calibrated_pathways":
            controls = ("calibrated_plausible",)
        elif method == "calibrated_pathways_guarded":
            controls = ("calibrated_plausible_guarded",)
        else:
            controls = ()
        for control in controls:
            incremental = rr - frame[f"{control}_rr"].to_numpy()
            report["methods"][method][f"delta_vs_{control}"] = float(incremental.mean())
            report["methods"][method][f"ci95_vs_{control}"] = np.quantile(
                incremental[ix].mean(axis=1), [0.025, 0.975]).tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "fragment_promotion_queries.csv", index=False)
    (args.out / "fragment_promotion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "fragment_promotion_models.json").write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
