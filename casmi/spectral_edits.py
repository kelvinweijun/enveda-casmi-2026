"""Propose mass-consistent structural variants of measured spectral analogues."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from .analogue_neighborhood import DIM, encode_spectra, index_spectra, normalize, reference_rows
from .chemistry import neutral_mass


def edit_patterns():
    pairs = [
        ('methyl', 14.015650, '[O,N;!H0;+0:1]', '[*:1]C', '[O,N:1]-[CH3]', '[*:1]'),
        ('hydroxy', 15.994915, '[C,c;!H0;+0:1]', '[*:1]O', '[C,c:1]-[OH1]', '[*:1]'),
        ('acetyl', 42.010565, '[O,N;!H0;+0:1]', '[*:1]C(=O)C', '[O,N:1]-C(=O)[CH3]', '[*:1]'),
        ('carbonyl_reduction', 2.015650, '[C:1]=[O:2]', '[C:1]-[O:2]', '[C;!H0:1]-[OH1:2]', '[C:1]=[O:2]'),
        ('alkene_reduction', 2.015650, '[C:1]=[C:2]', '[C:1]-[C:2]', '[C;!H0:1]-[C;!H0:2]', '[C:1]=[C:2]'),
    ]
    for name, delta, ring in (
        ('hexosyl', 162.052824, 'C1OC(CO)C(O)C(O)C1O'),
        ('pentosyl', 132.042259, 'C1OCC(O)C(O)C1O'),
        ('deoxyhexosyl', 146.057909, 'C1OC(C)C(O)C(O)C1O'),
        ('hexuronyl', 176.032088, 'C1OC(C(=O)O)C(O)C(O)C1O'),
    ):
        pairs.append((name, delta, '[O;H1;+0:1]', '[*:1]' + ring, '[O;X2:1]-' + ring, '[*:1]'))
    patterns = []
    for name, delta, sub, product, reverse_sub, reverse_product in pairs:
        patterns.append((name, delta, rdChemReactions.ReactionFromSmarts(sub + '>>' + product)))
        patterns.append(('remove_' + name, -delta, rdChemReactions.ReactionFromSmarts(reverse_sub + '>>' + reverse_product)))
    return patterns


PATTERNS = edit_patterns()


def targeted_search(train, mapping, query, blocked, with_control=False, deltas_by_molecule=None,
                    energy_strata=False, include_screen=False):
    """Search references in the exact formula-difference windows before computing spectrum similarity."""
    query = query.reset_index(drop=True)
    if energy_strata:
        from .energy_references import median_energy, reference_scans
        refs = reference_scans(train,mapping,blocked,query.adduct.dropna().unique(),include_screen)
        query_energy = query.collision_energy_ev.map(median_energy).to_numpy()
    else:
        if include_screen:
            raise ValueError('Screening references require an energy-stratified reference bank')
        refs = reference_rows(train, mapping, blocked, query.adduct.unique())
    ref_mass = mapping.drop_duplicates('identity_group').set_index('identity_group').mono_mass
    refs['neutral_mass'] = refs.identity_group.map(ref_mass)
    refs = refs.loc[np.isfinite(refs.neutral_mass)]
    observed = neutral_mass(query.precursor_mz.to_numpy(), query.adduct.to_numpy())
    mass = pd.Series(observed).groupby(query.molecule_id).transform('median').to_numpy()
    windows, donors = {}, {}
    deltas = np.unique([p[1] for p in PATTERNS])
    for adduct, ix in query.groupby('adduct', sort=False).indices.items():
        bank = refs.loc[refs.adduct.eq(adduct)].sort_values('neutral_mass')
        masses = bank.neutral_mass.to_numpy()
        ids = bank.index.to_numpy()
        for qi in ix:
            active = (deltas if deltas_by_molecule is None else
                      np.asarray(deltas_by_molecule.get(query.molecule_id.iat[qi], ()), dtype=float))
            if not len(active):
                continue
            tol = max(.004, mass[qi] * 12e-6)
            lower = np.searchsorted(masses, mass[qi] - active - tol)
            upper = np.searchsorted(masses, mass[qi] - active + tol, side='right')
            windows[qi] = np.unique(np.concatenate([ids[a:b] for a, b in zip(lower, upper)]))
            if with_control:
                other = ix[query.molecule_id.to_numpy()[ix] != query.molecule_id.iat[qi]]
                if len(other):
                    distance = np.abs(mass[other] - mass[qi])
                    if energy_strata and np.isfinite(query_energy[qi]):
                        distance += .15 * np.nan_to_num(np.abs(query_energy[other] - query_energy[qi]),nan=15.)
                    donors[qi] = other[np.argmin(distance)]
    used = np.unique(np.concatenate(list(windows.values()))) if windows else np.empty(0, dtype=np.int64)
    columns = ['molecule_id', 'spectrum_id', 'reference', 'similarity']
    if not len(used):
        empty = pd.DataFrame(columns=columns)
        return (empty, empty.copy()) if with_control else empty
    selected = refs.loc[used]
    print(f'Exact edit windows cover {len(used)} reference scans', flush=True)
    bank = index_spectra(train, selected)
    if energy_strata:
        coverage = selected.groupby(['identity_group','adduct'],observed=True).energy.transform('size')
        reference_weights = 1. / coverage.to_numpy()
        df = np.zeros(DIM)
        for start in range(0,bank.shape[0],4096):
            stop = min(start+4096,bank.shape[0])
            lo,hi = bank.indptr[[start,stop]]
            weights = np.repeat(reference_weights[start:stop],np.diff(bank.indptr[start:stop+1]))
            df += np.bincount(bank.indices[lo:hi],weights=weights,minlength=DIM)
        docs = reference_weights.sum()
        ref_energy = selected.energy.to_numpy()
    else:
        df = np.bincount(bank.indices, minlength=DIM)
        docs = len(used)
    idf = np.sqrt(np.clip(np.log((docs + 1) / (df + 1)), 1., 8.)).astype(np.float32)
    bank = normalize(bank, idf)
    query_vectors = normalize(encode_spectra(query[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                                             .itertuples(index=False, name=None)), idf)
    groups = selected.identity_group.to_numpy()
    rows, controls = [], []
    for qi, ids in windows.items():
        if not len(ids):
            continue
        loc = np.searchsorted(used, ids)
        mid, sid = query.molecule_id.iat[qi], query.spectrum_id.iat[qi]
        inputs = [(qi, rows)]
        if qi in donors:
            inputs.append((donors[qi], controls))
        subset = bank[loc]
        for source, output in inputs:
            sims = (subset @ query_vectors[source].T).toarray().ravel()
            if energy_strata and np.isfinite(query_energy[source]):
                distance = np.abs(ref_energy[loc] - query_energy[source])
                sims -= .0015 * np.minimum(np.nan_to_num(distance,nan=8.),50.)
            top = np.flatnonzero(sims >= .16)
            if energy_strata:
                ranked = top[np.argsort(-sims[top],kind='stable')]
                _, first = np.unique(groups[loc[ranked]],return_index=True)
                top = ranked[np.sort(first)[:24]]
            elif len(top) > 24:
                top = top[np.argpartition(sims[top], -24)[-24:]]
            output.extend((mid, sid, int(groups[loc[p]]), float(sims[p])) for p in top)
    real = pd.DataFrame(rows, columns=columns)
    return (real, pd.DataFrame(controls, columns=columns)) if with_control else real


@lru_cache(maxsize=25000)
def enumerate_products(parent, method):
    mol = Chem.MolFromSmiles(parent)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    pattern = PATTERNS[method][2]
    mass = rdMolDescriptors.CalcExactMolWt(mol) + PATTERNS[method][1]
    products = set()
    for (new,) in pattern.RunReactants((mol,)):
        try:
            Chem.SanitizeMol(new)
            # Generic mapped atoms can retain explicit hydrogen. The exact product mass must agree with the edit.
            if abs(rdMolDescriptors.CalcExactMolWt(new) - mass) < .001:
                products.add(Chem.MolToSmiles(new, isomericSmiles=False))
        except (RuntimeError, ValueError):
            continue
    return tuple(sorted(products))


def propose(query, hits, catalog):
    observed = query[['molecule_id', 'adduct', 'precursor_mz']].copy()
    observed['mass'] = neutral_mass(observed.precursor_mz.to_numpy(), observed.adduct.to_numpy())
    masses = observed.groupby('molecule_id').mass.median()
    ref = catalog.drop_duplicates('identity_group').set_index('identity_group')
    rows = []
    for mid, scans in hits.groupby('molecule_id', sort=False):
        target = masses[mid]
        tol = max(.004, target * 12e-6)
        parents = scans.groupby('reference').similarity.max().sort_values(ascending=False)
        support = defaultdict(dict)
        for group, similarity in parents.items():
            rmass = ref.mono_mass.at[group]
            for method, (name, delta, _) in enumerate(PATTERNS):
                if abs((target - rmass) - delta) > tol:
                    continue
                products = enumerate_products(ref.smiles.at[group], method)
                if not products:
                    continue
                adjusted = float(similarity - .035 * np.log2(len(products)))
                for product in products:
                    support[product][group] = (adjusted, name)
        for smi, evidence in support.items():
            ordered = sorted(evidence.values(), reverse=True)
            score = ordered[0][0] + .04 * np.log2(len(evidence))
            rows.append((mid, smi, score, len(evidence), ordered[0][1]))
    result = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'score', 'supporting_parents', 'edit'])
    return result.sort_values(['molecule_id', 'score', 'smiles'], ascending=[True, False, True])
