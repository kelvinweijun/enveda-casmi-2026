"""Replay a transfer of source-trained formula evidence on fixed archived candidate lists."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.chemistry import metric_key
from casmi.formula_evidence import FEATURES
from casmi.formula_promotion import choose_formula_slot, proposal_features


def rr(keys, label):
    return 1 / (keys.index(label) + 1) if label in keys else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("tools/_valmist"))
    parser.add_argument("--formula-report", type=Path, required=True)
    parser.add_argument("--formula-queries", type=Path, required=True)
    parser.add_argument("--isomer-replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from rdkit import rdBase

    RDLogger.DisableLog("rdApp.*")
    names = ("cands", "cand_keys", "labels")
    candidates, keys, labels = [
        json.loads((args.panel / (name + ".json")).read_text(encoding="utf-8")) for name in names
    ]
    spectra = pd.read_parquet(args.panel / "val_test.parquet")
    groups = {
        str(mid): list(s[["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].itertuples(index=False, name=None))
        for mid, s in spectra.groupby("molecule_id")
    }
    from_source = "enveda-np-examples"
    prior = json.loads(args.formula_report.read_text(encoding="utf-8"))["by_source"][from_source]
    weights = np.array([prior["formula_model_weights"][name] for name in FEATURES])
    source_queries = pd.read_csv(args.formula_queries, dtype=str, usecols=["identity", "raw_key"])
    # Exclude both raw and scorer keys from every sampled source. This is
    # stricter than excluding just the identities used by the selected fit.
    excludes = set(source_queries.identity) | set(source_queries.raw_key)
    rows = []
    methods = ("mass_prior", "fragment_prior")
    for mid, smiles in candidates.items():
        label = labels[mid]
        truth_index = keys[mid].index(label) if label in keys[mid] else -1
        base = rr(keys[mid], label)
        record = {"molecule_id": mid, "baseline_rr": base, "oracle_rr": base, "eligible": False,
                  "fit_overlap": False, "undetermined_identity": False}
        for m in methods:
            record[f"{m}_rr"], record[f"{m}_rank"] = base, 1
        # We need a canonical truth key to verify that its source was held out.
        truth = metric_key(smiles[truth_index]) if truth_index >= 0 else None
        if not truth:
            record["undetermined_identity"] = True
        elif truth in excludes or label in excludes:
            record["fit_overlap"] = True
        elif len(smiles) >= 2 and len(keys[mid]) == len(set(keys[mid])):
            proposal = proposal_features(smiles, groups[mid])
            if proposal is not None:
                slots, values = proposal
                record["eligible"] = True
                record["oracle_rr"] = 1.0 if truth_index in slots else base
                # Compare the same coefficients with and without fragment
                # inputs. Keep the formula's earliest original answer.
                for m, depth in zip(methods, (3, len(FEATURES))):
                    rank = choose_formula_slot(slots, values, weights[:depth])
                    order = list(keys[mid])
                    order[0], order[rank] = order[rank], order[0]
                    record[f"{m}_rr"], record[f"{m}_rank"] = rr(order, label), rank + 1
        rows.append(record)
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(261119)
    draws = rng.integers(len(frame), size=(10_000, len(frame)))
    report = {"rdkit": rdBase.rdkitVersion, "molecules": len(frame), "eligible": int(frame.eligible.sum()),
              "fit_overlap": int(frame.fit_overlap.sum()), "undetermined_identity": int(frame.undetermined_identity.sum()),
              "baseline_mrr": float(frame.baseline_rr.mean()), "oracle_mrr": float(frame.oracle_rr.mean()),
              "methods": {}}
    for m in methods:
        delta = (frame[f"{m}_rr"] - frame.baseline_rr).to_numpy()
        report["methods"][m] = {
            "mrr": float(frame[f"{m}_rr"].mean()), "delta": float(delta.mean()),
            "ci95": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "swaps": int((frame[f"{m}_rank"] > 1).sum()),
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
        }
    diff = (frame.fragment_prior_rr - frame.mass_prior_rr).to_numpy()
    report["fragment_delta_vs_mass"] = float(diff.mean())
    report["fragment_ci95_vs_mass"] = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist()
    if args.isomer_replay:
        names = ("calibrated_plausible", "calibrated_plausible_confirmed")
        cols = ["molecule_id", "baseline_rr", *(f"{m}_rr" for m in names)]
        isomer = pd.read_csv(args.isomer_replay, usecols=cols).set_index("molecule_id")
        isomer = isomer.reindex(frame.molecule_id)
        if len(frame) != len(isomer) or not np.allclose(isomer.baseline_rr, frame.baseline_rr):
            raise ValueError("The formula and isomer replays must use the same queries and baseline")
        report["formula_first_stacks"] = {}
        for method in names:
            original = isomer[f"{method}_rr"].to_numpy()
            stacked = np.where(frame.fragment_prior_rank > 1, frame.fragment_prior_rr, original)
            delta = stacked - original
            report["formula_first_stacks"][method] = {
                "mrr": float(stacked.mean()), "delta_vs_isomer_only": float(delta.mean()),
                "ci95": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum()),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "formula_arbitration_queries.csv", index=False)
    (args.out / "formula_arbitration_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
