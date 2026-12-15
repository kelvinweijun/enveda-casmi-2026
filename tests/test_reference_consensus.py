"""Regression checks for repeated collision energies, isomer competition and replay input routing."""

import numpy as np
import pandas as pd

from casmi.reference_consensus import choose_proposal, team_cosine


def matches():
    columns = ['key', 'smiles', 'condition', 'entropy', 'fragment_peaks']
    return pd.DataFrame([('A', 'CCO', 'pos|20', .91, 9), ('A', 'CCO', 'pos|40', .83, 8),
                         ('B', 'COC', 'pos|20', .69, 8)], columns=columns)


def test_repeated_energy_and_competing_identity():
    rows = matches()
    assert choose_proposal(rows, .5, 'entropy_consensus') == ('A', 'CCO', False)
    assert choose_proposal(rows, .5, 'cross_adduct') is None
    two_ions = rows.copy()
    two_ions.loc[1, 'condition'] = 'neg|40'
    assert choose_proposal(two_ions, .5, 'cross_adduct') == ('A', 'CCO', False)
    duplicate = pd.concat([rows.iloc[[0]], rows.iloc[[0]], rows.iloc[[2]]], ignore_index=True)
    assert choose_proposal(duplicate, .5, 'entropy_consensus') is None
    competing = rows.copy()
    competing.loc[2, 'entropy'] = .91
    competing.loc[3] = ['B', 'COC', 'pos|40', .82, 8]
    assert choose_proposal(competing, .5, 'entropy_consensus') is None
    assert choose_proposal(rows, .93, 'entropy_consensus') is None


def test_two_pointer_cosine_matches_team_window():
    rng = np.random.default_rng(261120)
    for _ in range(32):
        q, r = (np.sort(rng.integers(10, 35, size=15)) for _ in range(2))
        qw, rw = rng.random(len(q)), rng.random(len(r))
        used = set()
        total = 0.0
        for a, intensity in zip(q, qw):
            for j, b in enumerate(r):
                if a - 1 <= b <= a + 2 and j not in used:
                    used.add(j)
                    total += intensity * rw[j]
                    break
        normq, normr = np.linalg.norm(qw), np.linalg.norm(rw)
        score, count = team_cosine(q, qw, normq, r, rw, normr)
        assert count == len(used) and np.isclose(score, total / (normq * normr))
