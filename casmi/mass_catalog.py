"""Retrieve structural candidates near the neutral precursor mass and score their spectra."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .chemistry import ADDUCTS, neutral_mass
from .scoring_identity import composition, connectivity


MODEL_WEIGHTS = {'ridge': .50, 'forward': .25, 'direct': .25}


def candidates_by_mass(query, catalog):
    """Search a fixed structure catalogue using the available adduct measurements."""
    supported = query.loc[query.adduct.isin(ADDUCTS), ['molecule_id', 'adduct', 'precursor_mz']].copy()
    supported['mass'] = neutral_mass(supported.precursor_mz, supported.adduct)
    supported = supported.loc[np.isfinite(supported.mass) & supported.mass.gt(0)]
    catalog = catalog.loc[np.isfinite(catalog.mass)].sort_values('mass', kind='stable')
    masses = catalog.mass.to_numpy()
    records = []
    for mid, scan in supported.groupby('molecule_id', sort=False):
        # Prefer the common adducts when their neutral masses are available.
        plain = scan.loc[scan.adduct.isin({'[M+H]+', '[M-H]-'}), 'mass']
        mass = float((plain if len(plain) else scan.mass).median())
        tolerance = max(.004, 15e-6 * mass)
        low, high = np.searchsorted(masses, (mass - tolerance, mass + tolerance), side='left')
        cut = catalog.iloc[low:high].assign(error=(masses[low:high] - mass) / tolerance)
        if not cut.empty:
            records.append(cut.assign(molecule_id=mid))
    columns = ['molecule_id', 'smiles', 'catalog', 'error']
    if not records:
        return pd.DataFrame(columns=columns)
    matches = pd.concat(records, ignore_index=True)
    matches['error'] = matches.error.abs()
    return matches.sort_values(['error', 'smiles'], kind='stable').drop_duplicates(
        ['molecule_id', 'smiles', 'catalog'])[columns]


def score_matches(anchor, matches, query, models, *, with_control=False):
    """Score the catalogue and original guesses with the same candidate models."""
    proposals = matches.groupby('molecule_id', sort=False).smiles.agg(list)
    pools = {mid: list(dict.fromkeys(anchor[mid] + new)) for mid, new in proposals.items()}
    index = ['molecule_id', 'smiles']
    scores = None
    for name, score, checkpoint in models:
        result = score(pools, query, checkpoint, with_control=with_control).set_index(index)
        channels = ['analogue', 'control'] if with_control else ['analogue']
        result = result.loc[result.eligible, channels].add_prefix(f'{name}_')
        scores = result if scores is None else scores.join(result, how='inner', validate='one_to_one')
    return scores


def ordered_matches(scores, matches, catalog_names, *, channel='analogue'):
    """Fuse within-molecule candidate percentiles across the three spectral models."""
    index = ['molecule_id', 'smiles']
    selected = matches.loc[matches.catalog.isin(catalog_names)].drop_duplicates(index).set_index(index)
    joined = selected[['error']].join(scores, how='inner', validate='one_to_one')
    columns = {f'{name}_{channel}': weight for name, weight in MODEL_WEIGHTS.items()}
    ranks = joined.groupby(level='molecule_id')[list(columns)].rank(pct=True)
    joined['ensemble'] = ranks.mul(pd.Series(columns)).sum(axis=1)
    joined['ridge'] = joined[f'ridge_{channel}']
    return joined.reset_index().sort_values(['ensemble', 'ridge', 'error', 'smiles'],
                                            ascending=[False, False, True, True], kind='stable')


def append_proposals(anchor, ranked, *, slots=1):
    """Fill the final slots with new scorer identities and preserve the earlier guesses."""
    result = dict(anchor)
    for mid, rows in ranked.groupby('molecule_id', sort=False):
        base = anchor[mid]
        elements = defaultdict(list)
        for guess in base:
            elements[composition(guess)].append(guess)
        new = []
        for guess in rows.smiles:
            formula = composition(guess)
            key = connectivity(guess)
            if key is None or any(connectivity(s) == key for s in elements[formula]):
                continue
            new.append(guess)
            elements[formula].append(guess)
            if len(new) == slots:
                break
        if new:
            result[mid] = base[:25 - len(new)] + new
    return result
