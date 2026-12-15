"""Apply only the source-trained cross-formula decision to the frozen output."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.chemistry import PROTON, formula_mass
from casmi.formula_evidence import FEATURES
from casmi.formula_promotion import choose_formula_slot, proposal_features


def read_anchor(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != ["molecule_id", "smiles"] or frame.empty or not frame.molecule_id.is_unique:
        raise ValueError("Expected one candidate list for each unique molecule")
    candidates = {mid: value.split(";") for mid, value in frame.itertuples(index=False)}
    if any(not mid or not 1 <= len(s) <= 25 or not all(s) or len(set(s)) != len(s)
           for mid, s in candidates.items()):
        raise ValueError("The anchor has missing, duplicate, or excessive candidates")
    return frame, candidates


def write_report(report, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def apply(anchor, queries, model, output, report_path, mode):
    frame, candidates = read_anchor(anchor)
    columns = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    spectra = pd.read_parquet(queries, columns=["molecule_id", *columns])
    spectra["molecule_id"] = spectra.molecule_id.astype(str)
    if set(candidates) != set(spectra.molecule_id):
        raise ValueError("The effective spectra and anchor cover different molecules")
    weights = json.loads(model.read_text(encoding="utf-8"))["weights"]
    if len(weights) != len(FEATURES) or not np.isfinite(weights).all():
        raise ValueError("Invalid formula coefficient vector")
    changed, eligible = 0, 0
    output_hash = anchor_hash = hashlib.sha256(anchor.read_bytes()).hexdigest()
    if mode == "formula":
        positions = {}
        for mid, rows in spectra.groupby("molecule_id", sort=False):
            inputs = list(rows[columns].itertuples(index=False, name=None))
            proposal = proposal_features(candidates[mid], inputs)
            if proposal is None:
                continue
            eligible += 1
            positions[mid] = choose_formula_slot(*proposal, weights)
        for mid, slot in positions.items():
            if slot > 0:
                s = candidates[mid]
                s[0], s[slot] = s[slot], s[0]
                changed += 1
        if changed:
            frame["smiles"] = [";".join(candidates[mid]) for mid in frame.molecule_id]
            temporary = output.with_suffix(".formula_pending")
            frame.to_csv(temporary, index=False)
            checked, new_candidates = read_anchor(temporary)
            if not checked.equals(frame) or any(
                set(a.split(";")) != set(new_candidates[mid])
                for mid, a in read_anchor(anchor)[0].itertuples(index=False)
            ):
                raise RuntimeError("Formula output changed the candidate set")
            output_hash = hashlib.sha256(temporary.read_bytes()).hexdigest()
            os.replace(temporary, output)
    if not changed and output != anchor:
        output.write_bytes(anchor.read_bytes())
    report = {
        "mode": mode, "molecules": len(frame), "formula_eligible": eligible, "formula_swaps": changed,
        "anchor_sha256": anchor_hash, "output_sha256": output_hash, "candidate_sets_preserved": True,
        "rdkit": rdBase.rdkitVersion,
    }
    write_report(report, report_path)
    return report


def selfcheck(report_path):
    """Prove that the control is byte-identical and the physical path can swap."""
    wrong, supported = "CCCCCCCC", "OCC1OC(O)C(O)C(O)C1O"
    with TemporaryDirectory(prefix="casmi-formula-only-") as d:
        root = Path(d)
        anchor, test, weights, target = (root / f for f in ("anchor.csv", "test.parquet", "model.json", "answer.csv"))
        pd.DataFrame([("synthetic", f"{wrong};{supported}")], columns=["molecule_id", "smiles"]).to_csv(anchor, index=False)
        products = [formula_mass(f) + PROTON for f in ("C2H4O2", "C3H6O3", "C4H8O4")]
        pd.DataFrame([{
            "molecule_id": "synthetic", "adduct": "[M+H]+", "precursor_mz": formula_mass("C6H12O6") + PROTON,
            "ms2_mzs": products, "ms2_normalized_intensities": [0.3, 0.4, 0.3],
        }]).to_parquet(test, index=False)
        coeffs = [0.0] * len(FEATURES)
        coeffs[FEATURES.index("peak_coverage")] = 8.0
        weights.write_text(json.dumps({"weights": coeffs}), encoding="utf-8")
        control = apply(anchor, test, weights, target, root / "control.json", "control")
        assert target.read_bytes() == anchor.read_bytes()
        result = apply(anchor, test, weights, target, root / "formula.json", "formula")
        assert result["formula_swaps"] == 1 and read_anchor(target)[1]["synthetic"] == [supported, wrong]
        write_report({"synthetic_ok": True, "control_swaps": control["formula_swaps"],
                      "formula_swaps": result["formula_swaps"], "rdkit": rdBase.rdkitVersion}, report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    method = commands.add_parser("apply")
    for name in ("anchor", "queries", "model", "output", "report-path"):
        method.add_argument("--" + name, type=Path, required=True)
    method.add_argument("--mode", choices=["control", "formula"], required=True)
    check = commands.add_parser("selfcheck")
    check.add_argument("--report-path", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    RDLogger.DisableLog("rdApp.*")
    {"apply": apply, "selfcheck": selfcheck}[command](**args)


if __name__ == "__main__":
    main()
