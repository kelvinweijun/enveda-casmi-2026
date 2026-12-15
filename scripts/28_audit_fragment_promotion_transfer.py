"""Measure coverage and swap rates on a frozen candidate list without reading labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi.fragment_promotion import chosen_challenger, pair_features, proposal_evidence
from casmi.fragment_evidence import FEATURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--spectra", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    anchor = pd.read_csv(args.anchor, dtype=str, keep_default_na=False)
    scores = pd.read_parquet(args.evidence, columns=["molecule_id", "smiles", "neural_score", "neural_ok"])
    spectra = pd.read_parquet(args.spectra)
    masks = scores.neural_ok.fillna(False) & np.isfinite(scores.neural_score)
    scores = scores.loc[masks].drop_duplicates(["molecule_id", "smiles"])
    score_by_query = {str(k): dict(zip(v.smiles, v.neural_score)) for k, v in scores.groupby("molecule_id")}
    scan_by_query = {str(k): list(v.itertuples(index=False)) for k, v in spectra.groupby("molecule_id")}
    if not anchor.molecule_id.is_unique or set(anchor.molecule_id) != set(scan_by_query):
        raise ValueError("Frozen candidate CSV and spectra must cover the same unique query IDs")
    calibrated = json.loads(args.models.read_text(encoding="utf-8"))
    include_pathways = any(any(c >= len(FEATURES) for c in m["columns"]) for m in calibrated["models"].values())
    records = []
    for row in anchor.itertuples(index=False):
        candidates = row.smiles.split(";")
        data, scans = proposal_evidence(candidates, scan_by_query[row.molecule_id], include_pathways)
        stored = score_by_query.get(row.molecule_id, {})
        found = [candidate in stored for candidate in candidates]
        record = {"molecule_id": row.molecule_id, "eligible": data is not None,
                  "has_all_neural_scores": all(found), "scans_used": scans}
        for method, model in calibrated["models"].items():
            record[f"{method}_rank"] = 1
            record[f"{method}_max_probability"] = None
            if data is None or not all(found):
                continue
            slots, evidence = data
            x = pair_features(slots, evidence, [stored[s] for s in candidates], model["columns"])
            probabilities = expit(x @ np.asarray(model["weights"]) + model["intercept"])
            record[f"{method}_max_probability"] = float(probabilities.max())
            best = chosen_challenger(probabilities, evidence, model["threshold"], model["min_plausible_delta"])
            if best is not None:
                record[f"{method}_rank"] = int(slots[best + 1]) + 1
        records.append(record)
    frame = pd.DataFrame(records)
    report = {"rows": int(len(frame)), "fragment_eligible": int(frame.eligible.sum()),
              "full_neural_coverage": int(frame.has_all_neural_scores.sum()),
              "both": int((frame.eligible & frame.has_all_neural_scores).sum()),
              "swap_counts": {m: int((frame[f"{m}_rank"] > 1).sum()) for m in calibrated["models"]},
              "max_total_rr_gain": {m: float((1 - 1 / frame[f"{m}_rank"]).sum())
                                    for m in calibrated["models"]},
              "anchor_sha256": hashlib.sha256(args.anchor.read_bytes()).hexdigest(),
              "labels_used": False}
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "fragment_transfer_audit.csv", index=False)
    (args.out / "fragment_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
