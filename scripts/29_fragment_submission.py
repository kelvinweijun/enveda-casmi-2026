"""Score and apply a single calibrated top-rank swap to an existing submission."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import RDLogger, rdBase
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.fragment_promotion import chosen_challenger, pair_features, proposal_evidence
from casmi.formula_promotion import choose_formula_slot, proposal_features


COLUMNS = ["molecule_id", "smiles"]
KEY_COLUMNS = COLUMNS + ["baseline_rank"]


def read_submission(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != COLUMNS or frame.empty or not frame.molecule_id.is_unique:
        raise ValueError("Expected one candidate list per unique molecule_id")
    for mid, text in frame.itertuples(index=False):
        candidates = text.split(";")
        if not mid or not 1 <= len(candidates) <= 25 or not all(candidates) or len(set(candidates)) != len(candidates):
            raise ValueError(f"Invalid candidate list for {mid}")
    return frame


def prepare(anchor, queries, output):
    frame = read_submission(anchor)
    spectra_ids = set(pd.read_parquet(queries, columns=["molecule_id"]).molecule_id.astype(str))
    if not spectra_ids or not spectra_ids <= set(frame.molecule_id):
        raise ValueError("Effective spectra must identify a nonempty subset of the anchor")
    rows = [(mid, smiles, rank, True) for mid, text in frame.itertuples(index=False)
            if mid in spectra_ids for rank, smiles in enumerate(text.split(";"), 1)]
    pd.DataFrame(rows, columns=KEY_COLUMNS + ["processed"]).to_parquet(output, index=False)
    print(f"[fragment] prepared {len(rows)} candidates across {len(spectra_ids)} molecules", flush=True)


def read_scores(path, requested, label):
    scores = pd.read_parquet(path, columns=KEY_COLUMNS + ["neural_score", "neural_ok"])
    scores["molecule_id"] = scores.molecule_id.astype(str)
    merged = requested.merge(scores, how="outer", on=KEY_COLUMNS, validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError(f"{label} did not return the exact requested candidates and ranks")
    return merged.drop(columns="_merge").rename(columns={
        "neural_score": f"{label}_score", "neural_ok": f"{label}_ok",
    })


def zscore(values):
    return (values - values.mean()) / max(float(values.std()), 1e-6)


def apply(anchor, queries, requested, public, second, models, policy, output, audit_dir):
    frame = read_submission(anchor)
    spectra = pd.read_parquet(queries)
    spectra_by_id = {str(mid): list(rows.itertuples(index=False))
                     for mid, rows in spectra.groupby("molecule_id", sort=False)}
    requested = pd.read_parquet(requested, columns=KEY_COLUMNS)
    requested["molecule_id"] = requested.molecule_id.astype(str)
    if set(spectra_by_id) != set(requested.molecule_id):
        raise ValueError("Candidate requests and effective spectra cover different molecules")
    scores = read_scores(public, requested, "public").merge(
        read_scores(second, requested, "second"), on=KEY_COLUMNS, validate="one_to_one")
    scores_by_id = {mid: rows.sort_values("baseline_rank", kind="stable")
                    for mid, rows in scores.groupby("molecule_id", sort=False)}
    bundle = json.loads(models.read_text(encoding="utf-8"))
    model = bundle["models"][policy]
    formula_weights = bundle.get("formula_prior_weights")
    weights = np.asarray(model["weights"], dtype=float)
    ordered, audit = [], []
    for mid, text in frame.itertuples(index=False):
        candidates = text.split(";")
        rows = spectra_by_id.get(mid, [])
        scored = scores_by_id.get(mid)
        supported = False
        neural_ok = False
        rank = 1
        reason = "unchanged"
        max_probability = None
        if formula_weights and rows:
            scans = [(r.adduct, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in rows]
            formula_proposal = proposal_features(candidates, scans)
            if formula_proposal is not None:
                slot = choose_formula_slot(*formula_proposal, formula_weights)
                if slot:
                    rank, reason = slot + 1, "formula"
        if scored is not None:
            if scored.smiles.tolist() != candidates or scored.baseline_rank.tolist() != list(range(1, len(candidates) + 1)):
                raise ValueError(f"Scored candidate rows are misaligned for {mid}")
            pub = scored.public_score.to_numpy(dtype=float)
            other = scored.second_score.to_numpy(dtype=float)
            neural_ok = bool(scored.public_ok.eq(True).all() and scored.second_ok.eq(True).all()
                             and np.isfinite(pub).all() and np.isfinite(other).all())
            if neural_ok and rank == 1:
                data, _ = proposal_evidence(candidates, rows)
                supported = data is not None
                if supported:
                    slots, evidence = data
                    blend = 0.5 * zscore(pub) + 0.5 * zscore(other)
                    feats = pair_features(slots, evidence, blend, model["columns"])
                    probabilities = expit(feats @ weights + model["intercept"])
                    max_probability = float(probabilities.max())
                    choice = chosen_challenger(probabilities, evidence, model["threshold"],
                                               model["min_plausible_delta"])
                    if choice is not None:
                        slot = int(slots[choice + 1])
                        rank, reason = slot + 1, "isomer"
        candidates[0], candidates[rank - 1] = candidates[rank - 1], candidates[0]
        ordered.append(";".join(candidates))
        audit.append((mid, neural_ok, supported, rank, max_probability, reason))
    audit = pd.DataFrame(audit, columns=["molecule_id", "neural_ok", "fragment_eligible",
                                         "promoted_rank", "max_model_score", "reason"])
    if not audit.neural_ok.any():
        raise RuntimeError("No successful rescoring for the two neural models")
    updated = frame.assign(smiles=ordered)
    if not all(sorted(a.split(";")) == sorted(b.split(";")) for a, b in zip(frame.smiles, updated.smiles)):
        raise AssertionError("A submission candidate set changed")
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_dir / "fragment_submission_audit.csv", index=False)
    temporary = output.with_suffix(".fragment_pending")
    updated.to_csv(temporary, index=False)
    if not read_submission(temporary).equals(updated):
        raise AssertionError("Output failed its CSV round trip")
    report = {
        "policy": policy, "rows": len(frame), "rescored": int(audit.neural_ok.sum()),
        "fragment_eligible": int(audit.fragment_eligible.sum()),
        "swaps": int((audit.promoted_rank > 1).sum()), "threshold": model["threshold"],
        "formula_swaps": int(audit.reason.eq("formula").sum()),
        "isomer_swaps": int(audit.reason.eq("isomer").sum()),
        "min_plausible_delta": model["min_plausible_delta"],
        "anchor_sha256": hashlib.sha256(anchor.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
        "candidate_sets_preserved": True, "rdkit": rdBase.rdkitVersion,
    }
    os.replace(temporary, output)
    (audit_dir / "fragment_submission_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def selfcheck(models, policy, report_dir):
    # A synthetic pair of equal-formula structures with known fragment evidence.
    weaker = "COC(=O)Cc1ccc(O)cc1"
    stronger = "CCOC(=O)c1ccc(O)cc1"
    with TemporaryDirectory(prefix="fragment-check-") as temp:
        root = Path(temp)
        anchor, spectra, requested, scores, output = (
            root / name for name in ("anchor.csv", "spectra.parquet", "request.parquet",
                                     "neural.parquet", "submission.csv"))
        pd.DataFrame([("eligible", f"{weaker};{stronger}"), ("no_query", f"{weaker};{stronger}")],
                     columns=COLUMNS).to_csv(anchor, index=False)
        pd.DataFrame([{
            "molecule_id": "eligible", "adduct": "[M+H]+", "precursor_mz": 181.0859,
            "ms2_mzs": [65.0386, 77.0386, 105.0335, 119.0491, 137.0597],
            "ms2_normalized_intensities": [0.30, 0.10, 0.45, 0.05, 0.10],
        }]).to_parquet(spectra, index=False)
        prepare(anchor, spectra, requested)
        pd.read_parquet(requested).assign(neural_ok=True, neural_score=[0.0, 1.0]).to_parquet(scores, index=False)
        report = apply(anchor, spectra, requested, scores, scores, models, policy, output, root / "audit")
        updated = read_submission(output)
        if report["swaps"] != 1 or updated.smiles.tolist() != [f"{stronger};{weaker}", f"{weaker};{stronger}"]:
            raise AssertionError("Synthetic swap and preservation checks failed")
        report["synthetic_selfcheck"] = True
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "fragment_selfcheck.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, paths in {
        "prepare": ["anchor", "queries", "output"],
        "apply": ["anchor", "queries", "requested", "public", "second", "models", "output", "audit-dir"],
        "selfcheck": ["models", "report-dir"],
    }.items():
        command = commands.add_parser(name)
        for arg in paths:
            command.add_argument("--" + arg, type=Path, required=True)
        if name != "prepare":
            command.add_argument("--policy", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    RDLogger.DisableLog("rdApp.*")
    {"prepare": prepare, "apply": apply, "selfcheck": selfcheck}[command](**args)


if __name__ == "__main__":
    main()
