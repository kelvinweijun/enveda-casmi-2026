"""Recover two-step analogues using evidence of intermediate fragments in the measured spectrum."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .chemistry import neutral_mass
from .spectral_edits import PATTERNS, enumerate_products


SUGARS = ('hexosyl', 'pentosyl', 'deoxyhexosyl', 'hexuronyl')
SMALL = ('methyl', 'hydroxy', 'acetyl')
BY_NAME = {name: i for i, (name, _, _) in enumerate(PATTERNS)}
PATHS = [(BY_NAME[a], BY_NAME[b]) for a in (*SMALL, *SUGARS) for b in SUGARS]
LOSSES = np.unique([PATTERNS[j][1] for _, j in PATHS] + [PATTERNS[i][1] + PATTERNS[j][1] for i, j in PATHS])


def choose_paths(query):
    """Record pathways supported by a sugar loss and, when observed, an aglycone fragment."""
    spectra = query.loc[query.adduct.isin(('[M+H]+','[M-H]-'))]
    result = {}
    for mid, group in spectra.groupby('molecule_id', sort=False):
        support = np.zeros(len(LOSSES))
        for row in group.itertuples(index=False):
            mass = np.asarray(row.ms2_mzs, dtype=float)
            abundance = np.asarray(row.ms2_normalized_intensities, dtype=float)
            valid = np.isfinite(mass) & np.isfinite(abundance) & (mass > 45) & (mass < row.precursor_mz)
            if not valid.any() or abundance[valid].max() <= 0.:
                continue
            delta = row.precursor_mz - mass[valid]
            abundance = abundance[valid] / abundance[valid].max()
            error = np.abs(delta[:, None] - LOSSES)
            match = np.where(error <= max(.012, row.precursor_mz * 18e-6), abundance[:,None], 0.)
            support = np.maximum(support, match.max(axis=0))
        observed = dict(zip(LOSSES,support))
        paths = {}
        for i,j in PATHS:
            single = PATTERNS[j][1]
            total = PATTERNS[i][1] + single
            primary = observed[single]
            if primary >= .028:
                paths[i,j] = (float(primary), float(observed[total]))
        if paths:
            result[mid] = paths
    return result


@lru_cache(maxsize=8000)
def products(parent, first, last):
    intermediates = enumerate_products(parent, first)
    names = set()
    for middle in intermediates:
        names.update(enumerate_products(middle, last))
        if len(names) > 150:
            # Hundreds of possible isomers provide little location information.
            return ()
    return tuple(sorted(names))


def propose(query, hits, catalog, paths):
    neutral = pd.Series(neutral_mass(query.precursor_mz.to_numpy(),query.adduct.to_numpy()),index=query.index)
    masses = neutral.groupby(query.molecule_id).median()
    reference = catalog.drop_duplicates('identity_group').set_index('identity_group')
    rows = []
    for mid, hits_for_mid in hits.groupby('molecule_id',sort=False):
        mass = masses[mid]
        parents = hits_for_mid.groupby('reference').similarity.max().sort_values(ascending=False)
        proposed = defaultdict(dict)
        for group, similarity in parents.items():
            neutral_delta = mass - reference.mono_mass.at[group]
            parent = reference.smiles.at[group]
            for (first,last),(one,two) in paths[mid].items():
                total = PATTERNS[first][1] + PATTERNS[last][1]
                if abs(neutral_delta - total) > max(.004,12e-6*mass):
                    continue
                if two < .015 and similarity < .31:
                    continue
                hypotheses = products(parent,first,last)
                if not hypotheses:
                    continue
                score = float(similarity + .085 * np.sqrt(one) + .125 * np.sqrt(two)
                              - .035 * np.log2(len(hypotheses)))
                for s in hypotheses:
                    previous = proposed[s].get(group, (-np.inf, ''))
                    if score > previous[0]:
                        proposed[s][group] = (score, PATTERNS[first][0] + '+' + PATTERNS[last][0])
        for s, evidence in proposed.items():
            score, path = max(evidence.values())
            rows.append((mid,s,score + .045 * np.log2(len(evidence)),len(evidence),path))
    table = pd.DataFrame(rows,columns=['molecule_id','smiles','score','supporting_parents','edit'])
    return table.sort_values(['molecule_id','score','smiles'],ascending=[True,False,True])
