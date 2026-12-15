"""Choose a cross-formula challenger using a fitted MS/MS formula model."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from .chemistry import formula_mass
from .formula_evidence import ADDUCT_SHIFT, formula_features


@lru_cache(maxsize=10_000)
def _formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else ""


def proposal_features(smiles, scans):
    """Keep the earliest candidate for each formula represented in ranks 1–5."""
    representatives = {}
    counts = {}
    for i, candidate in enumerate(smiles):
        formula = _formula(candidate)
        if not formula or not np.isfinite(formula_mass(formula)):
            continue
        counts[formula] = counts.get(formula, 0) + 1
        if i < 5:
            representatives.setdefault(formula, i)
    formulas = list(representatives)
    slots = list(representatives.values())
    measured = [precursor - ADDUCT_SHIFT[adduct] for adduct, precursor, *_ in scans
                if adduct in ADDUCT_SHIFT and np.isfinite(precursor) and precursor > 0]
    if len(formulas) < 2 or slots[0] != 0 or not measured:
        return None
    values = formula_features(formulas, np.array([formula_mass(f) for f in formulas]),
                              np.array([counts[f] for f in formulas]), scans, np.median(measured))
    return slots, values


def choose_formula_slot(slots, features, weights):
    weight = np.asarray(weights, dtype=float)
    scores = features[:, :len(weight)] @ weight - 0.7 * np.log1p(slots)
    first = int(scores.argmax())
    return slots[first] if scores[first] - scores[0] >= 0.15 else 0
