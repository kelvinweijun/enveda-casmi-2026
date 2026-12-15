"""MRR@25 exactly as the competition scores it.

For every molecule: find the first guess whose *tautomer-canonical InChIKey
first block* matches the answer, credit 1/rank (0 if absent), average over
molecules.  Rank 1 -> 1.00, rank 2 -> 0.50, rank 3 -> 0.33, rank 25 -> 0.04.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .scoring_identity import connectivity, guess_slots

Truth = Union[str, Sequence[str], set]


def keys_from_cell(cell: str) -> List[Optional[str]]:
    """Return an identity or a nonmatch for every scored position."""
    return [connectivity(guess) for guess in guess_slots(cell)]


def reciprocal_rank(keys: Sequence[Optional[str]], truth: Truth) -> float:
    if isinstance(truth, str):
        wanted = {truth}
    else:
        wanted = set(truth)
    for i, key in enumerate(keys, start=1):
        if key in wanted:
            return 1.0 / i
    return 0.0


def mrr_at_k(pred_keys: Sequence[Sequence[Optional[str]]], truths: Sequence[Truth], k: int = 25) -> float:
    if not len(pred_keys):
        return 0.0
    scores = [reciprocal_rank(list(p)[:k], t) for p, t in zip(pred_keys, truths)]
    return float(np.mean(scores))


def score_submission(submission: pd.DataFrame, labels: Dict[str, Truth], k: int = 25) -> float:
    """MRR@25 of a ``molecule_id,smiles`` frame against a label mapping."""
    missing = [mid for mid in submission.molecule_id if mid not in labels]
    if missing:
        raise KeyError(f"{len(missing)} molecule_ids have no label, e.g. {missing[:3]}")
    pred = [keys_from_cell(s) for s in submission.smiles.tolist()]
    truths = [labels[m] for m in submission.molecule_id.tolist()]
    return mrr_at_k(pred, truths, k=k)


def rank_report(submission: pd.DataFrame, labels: Dict[str, Truth]) -> pd.DataFrame:
    """Per-molecule diagnostic: the rank of the first correct guess (0 = miss)."""
    rows = []
    for mid, cell in zip(submission.molecule_id, submission.smiles):
        keys = keys_from_cell(cell)
        truth = labels[mid]
        wanted = {truth} if isinstance(truth, str) else set(truth)
        rank = 0
        for i, key in enumerate(keys[:25], start=1):
            if key in wanted:
                rank = i
                break
        rows.append({"molecule_id": mid, "rank": rank,
                     "rr": 1.0 / rank if rank else 0.0, "n_guesses": len(keys)})
    return pd.DataFrame(rows)


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> List[str]:
    """Return a list of problems; empty means the file would be accepted."""
    problems: List[str] = []
    if set(submission.columns) != {"molecule_id", "smiles"}:
        problems.append(f"columns must be exactly ['molecule_id','smiles'], got {list(submission.columns)}")
        if not {"molecule_id", "smiles"}.issubset(submission.columns):
            return problems
    if len(submission) == 0:
        problems.append("submission is empty")
    if submission[["molecule_id", "smiles"]].isnull().any().any():
        problems.append("nulls in either column")
    if submission.molecule_id.duplicated().any():
        problems.append("duplicated molecule_id")
    counts = submission.smiles.map(lambda s: len(guess_slots(s)))
    if (counts == 0).any():
        problems.append(f"{int((counts == 0).sum())} rows contain no guesses")
    if (counts > 25).any():
        problems.append(f"{int((counts > 25).sum())} rows exceed 25 guesses")
    expected = set(sample.molecule_id)
    got = set(submission.molecule_id)
    if expected - got:
        problems.append(f"{len(expected - got)} molecule_ids missing")
    if got - expected:
        problems.append(f"{len(got - expected)} unexpected molecule_ids")
    return problems
