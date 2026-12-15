"""Restore same-formula candidates that fell below the original calibration range."""
import pandas as pd

from .shortlist_ranking import stage_features


def deep_features(anchor, previous, evidence, calibrated):
    if set(anchor) != set(previous) or set(anchor) != set(calibrated):
        raise ValueError('Candidate stages describe different groups of spectra')
    remaining = {m: s for m, s in anchor.items() if s == calibrated[m]}
    pairs = stage_features(remaining, previous, evidence, max_rank=16)
    pairs = pairs.loc[pairs['rank'].gt(8)].copy()
    supported = evidence.loc[evidence.main_rank.eq(1) & evidence.prefusion_rank.eq(1)
                             & evidence.ice.ge(.25) & evidence.gl.ge(.50)]
    candidates = {m: set(rows.smiles) for m, rows in supported.groupby('molecule_id', sort=False)}
    flags = [(anchor[m][i - 1] in candidates.get(m, ())) and (anchor[m][i - 1] in previous[m][:6])
             for m, i in pairs[['molecule_id', 'rank']].itertuples(index=False, name=None)]
    pairs['corroborated'] = pd.Series(flags, index=pairs.index, dtype=bool)
    return pairs


def place_deep(anchor, proposals, position=2):
    ranked = {m: list(s) for m, s in anchor.items()}
    for mid, rank in proposals[['molecule_id', 'rank']].itertuples(index=False, name=None):
        guesses = ranked[mid]
        guesses.insert(position - 1, guesses.pop(rank - 1))
    return ranked
