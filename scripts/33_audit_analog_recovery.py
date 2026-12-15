"""Price single-substitution analog recovery when the correct structure is withheld."""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]*)")
DELTAS = ("H2", "CH2", "O", "CO", "C2H2O", "C5H8O4", "C6H10O5", "C6H8O6")


def composition(formula):
    tokens = FORMULA_TOKEN.findall(formula)
    if "".join(element + count for element, count in tokens) != formula:
        return {}
    return {element: int(count or 1) for element, count in tokens}


def formula_key(counts):
    return tuple(sorted((element, n) for element, n in counts.items() if n))


@lru_cache(maxsize=10_000)
def structure_cores(smiles):
    """Find the exact attachment-marked cores and their heavy atom counts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
        return {}, 0, ""
    total = mol.GetNumHeavyAtoms()
    formula = CalcMolFormula(mol)
    cores = {}
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        split = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        pieces = Chem.GetMolFrags(split, asMols=True, sanitizeFrags=False)
        for piece in pieces:
            n = piece.GetNumHeavyAtoms()
            if n >= 7 and total - n <= 13:
                try:
                    Chem.SanitizeMol(piece)
                    key = Chem.MolToSmiles(piece, isomericSmiles=False)
                except (ValueError, RuntimeError):
                    continue
                cores[key] = n
    # A replaceable H is the zero-heavy-atom substituent. Attach an anonymous
    # marker to the same atom that would hold a larger substituent.
    if total >= 7:
        for atom in mol.GetAtoms():
            if not atom.GetTotalNumHs():
                continue
            builder = Chem.RWMol(mol)
            i = atom.GetIdx()
            target = builder.GetAtomWithIdx(i)
            if target.GetNumExplicitHs():
                target.SetNumExplicitHs(target.GetNumExplicitHs() - 1)
            dummy = builder.AddAtom(Chem.Atom(0))
            builder.AddBond(i, dummy, Chem.BondType.SINGLE)
            candidate = builder.GetMol()
            try:
                Chem.SanitizeMol(candidate)
                key = Chem.MolToSmiles(candidate, isomericSmiles=False)
            except (ValueError, RuntimeError):
                continue
            cores[key] = total
    return cores, total, formula


def is_analog(cores, count, reference):
    ref_cores, ref_count, _ = structure_cores(reference)
    shared = [n for key, n in cores.items() if key in ref_cores]
    return bool(shared and max(shared) >= 0.75 * min(count, ref_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("tools/_valmist"))
    parser.add_argument("--structures", type=Path, default=Path("kaggle_pairwise_structures/structures.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--misses-only", action="store_true")
    parser.add_argument("--max-per-formula", type=int, default=0, help="0 searches every eligible reference")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    cands = json.loads((args.panel / "cands.json").read_text(encoding="utf-8"))
    keys = json.loads((args.panel / "cand_keys.json").read_text(encoding="utf-8"))
    truth = json.loads((args.panel / "labels.json").read_text(encoding="utf-8"))
    if args.misses_only:
        truth = {mid: key for mid, key in truth.items() if key not in keys[mid]}
    catalog = pd.read_parquet(args.structures, columns=["inchikey14", "normalized_smiles", "molecular_formula", "key"])
    catalog = catalog.dropna()
    by_formula = {}
    by_key = {}
    for raw, smiles, formula, metric in catalog.itertuples(index=False, name=None):
        by_key.setdefault(raw, smiles)
        by_key.setdefault(metric, smiles)
        signature = formula_key(composition(formula))
        if signature:
            by_formula.setdefault(signature, []).append((raw, metric, smiles))
    rows = []
    for i, (mid, key) in enumerate(truth.items(), 1):
        rank = keys[mid].index(key) + 1 if key in keys[mid] else 0
        smiles = by_key.get(key)
        row = {"molecule_id": mid, "archived_rank": rank, "truth_structure_available": bool(smiles),
               "shortlist_analog": False, "catalog_analog": False, "catalog_compared": 0, "edit": None}
        if smiles:
            cores, count, formula = structure_cores(smiles)
            if cores:
                row["shortlist_analog"] = any(is_analog(cores, count, ref)
                                              for ref, k in zip(cands[mid], keys[mid]) if k != key and ref != smiles)
                parts = composition(formula)
                for delta in DELTAS:
                    if row["catalog_analog"]:
                        break
                    delta_parts = composition(delta)
                    for sign in (-1, 1):
                        target = dict(parts)
                        for symbol, n in delta_parts.items():
                            target[symbol] = target.get(symbol, 0) + sign * n
                        if any(n < 0 for n in target.values()):
                            continue
                        refs = by_formula.get(formula_key(target), ())
                        if args.max_per_formula:
                            refs = refs[:args.max_per_formula]
                        for raw, metric, ref in refs:
                            if raw == key or metric == key:
                                continue
                            row["catalog_compared"] += 1
                            if is_analog(cores, count, ref):
                                row["catalog_analog"] = True
                                row["edit"] = ("+" if sign > 0 else "-") + delta
                                break
                        if row["catalog_analog"]:
                            break
        rows.append(row)
        if i % 40 == 0 or i == len(truth) or args.misses_only:
            print(f"[analog] {i}/{len(truth)} audited", flush=True)
    frame = pd.DataFrame(rows)
    report = {"reference_cap_per_formula": args.max_per_formula}
    for label, part in (("all", frame), ("rank1", frame[frame.archived_rank.eq(1)]),
                        ("ranks2_to25", frame[frame.archived_rank.gt(1)]),
                        ("missing_from_25", frame[frame.archived_rank.eq(0)])):
        report[label] = {
            "queries": len(part),
            "truth_structure_available": int(part.truth_structure_available.sum()),
            "shortlist_analog": int(part.shortlist_analog.sum()),
            "catalog_analog": int(part.catalog_analog.sum()),
            "first_catalog_match_edits": part.edit.value_counts().to_dict(),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "analog_recovery_queries.csv", index=False)
    (args.out / "analog_recovery_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
