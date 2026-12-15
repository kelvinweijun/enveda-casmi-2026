"""Use calibrated pair evidence to decide whether to swap two existing ranks."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from .fragment_evidence import score_candidates


def _formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def proposal_evidence(smiles, rows, include_pathways=False):
    if len(smiles) < 2:
        return None, 0
    leader_formula = _formula(smiles[0])
    if not leader_formula:
        return None, 0
    slots = np.asarray([i for i, candidate in enumerate(smiles[:5]) if _formula(candidate) == leader_formula])
    if len(slots) < 2:
        return None, 0
    evidence, supported, scans = score_candidates([smiles[i] for i in slots], rows, include_pathways)
    if scans == 0 or not supported.all():
        return None, scans
    return (slots, evidence), scans


def pair_features(slots, evidence, neural_scores, columns):
    """Use relative neural scores so differences survive scorer scale changes."""
    values = np.asarray(neural_scores, dtype=float)
    if not np.isfinite(values).all() or not len(values):
        raise ValueError("Expected finite neural scores across the candidate list")
    scores = values[slots]
    spread = max(float(values.std()), 1e-6)
    differences = evidence[1:] - evidence[[0]]
    return np.column_stack([np.log1p(slots[1:]), (scores[1:] - scores[0]) / spread,
                            differences[:, columns]])


def chosen_challenger(probabilities, evidence, threshold, min_plausible_delta=None):
    eligible = probabilities >= threshold
    if min_plausible_delta is not None:
        eligible &= evidence[1:, 2] - evidence[0, 2] >= min_plausible_delta
    if not eligible.any():
        return None
    return int(np.where(eligible, probabilities, -np.inf).argmax())
