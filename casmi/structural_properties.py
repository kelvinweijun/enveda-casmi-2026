"""Infer structural properties from MS/MS after accounting for molecular formula."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors

from .analogue_neighborhood import BLOCK, encode_spectra

ADDUCT = {'positive': '[M+H]+', 'negative': '[M-H]-'}
ELEMENTS = (6, 7, 8, 15, 16, 9, 17, 35, 53)
PROPERTIES = ('aromatic_atoms', 'sp3_carbons', 'hydroxyls', 'carbonyls', 'acceptors',
              'aliphatic_rings', 'rotatable_bonds', 'logP', 'polar_area')
HYDROXYL = Chem.MolFromSmarts('[O;H1]')
CARBONYL = Chem.MolFromSmarts('[C;X3]=[O;X1]')


@lru_cache(maxsize=50000)
def describe(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or Chem.GetFormalCharge(molecule):
        return None
    atoms = list(molecule.GetAtoms())
    numbers = [a.GetAtomicNum() for a in atoms]
    counts = [numbers.count(z) for z in ELEMENTS]
    hydrogens = sum(a.GetTotalNumHs() for a in atoms)
    features = [1., *counts, hydrogens, np.sqrt(len(atoms)), np.log1p(counts[1]), np.log1p(counts[2])]
    values = [sum(a.GetIsAromatic() for a in atoms), counts[0] * rdMolDescriptors.CalcFractionCSP3(molecule),
              len(molecule.GetSubstructMatches(HYDROXYL)), len(molecule.GetSubstructMatches(CARBONYL)),
              Lipinski.NumHAcceptors(molecule), rdMolDescriptors.CalcNumAliphaticRings(molecule),
              Lipinski.NumRotatableBonds(molecule), Crippen.MolLogP(molecule), rdMolDescriptors.CalcTPSA(molecule)]
    return np.asarray(features), np.asarray(values)


def spectral_matrix(bank, bins):
    selected = bank[:, bins].tocsr().astype(np.float32)
    norms = np.sqrt(np.asarray(selected.multiply(selected).sum(axis=1)).ravel())
    return selected.multiply((1. / np.maximum(norms, 1.e-6))[:, None]).tocsr()


def fit(bank, formula, values, train):
    from scipy.linalg import solve
    selector = bank[train]
    counts = np.bincount(selector.indices, minlength=4 * BLOCK)
    bins = []
    for offset in range(0, 4 * BLOCK, BLOCK):
        eligible = np.flatnonzero(counts[offset:offset + BLOCK] >= 12) + offset
        bins.extend(eligible[np.argsort(-counts[eligible], kind='stable')[:384]])
    bins = np.asarray(sorted(bins), dtype=np.int32)
    X = spectral_matrix(bank, bins)
    f = formula[train]
    penalty = np.eye(f.shape[1]) * .1
    formula_coef = solve(f.T @ f + penalty, f.T @ values[train], assume_a='pos')
    residual = values - formula @ formula_coef
    # Whiten correlated counts so hydroxyl and acceptor evidence do not get counted twice.
    scales = np.maximum(residual[train].std(axis=0), .10)
    standardized = residual / scales
    eigenvalues, vectors = np.linalg.eigh(np.cov(standardized[train].T))
    whitening = (vectors / np.sqrt(.25 + .75 * np.maximum(eigenvalues, 0.))) @ vectors.T
    transform = whitening / scales[:, None]
    target = residual @ transform
    design = X[train]
    gram = (design.T @ design).toarray().astype(float)
    gram.flat[::len(gram) + 1] += 6.
    coef = solve(gram, design.T @ target[train], assume_a='pos')
    return dict(bins=bins, coef=coef.astype(np.float32), formula_coef=formula_coef, transform=transform), X @ coef, target


def predict(query, models):
    signals = {}
    for label, adduct in ADDUCT.items():
        rows = query.loc[query.adduct.eq(adduct)].reset_index(drop=True)
        if rows.empty:
            continue
        bank = encode_spectra(rows[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                              .itertuples(index=False, name=None))
        model = models[label]
        X = spectral_matrix(bank, model['bins'])
        predicted = X @ model['coef']
        for mid, group in rows.groupby('molecule_id', sort=False).indices.items():
            eligible = group[np.diff(X.indptr)[group] >= 3]
            if len(eligible):
                signals.setdefault(mid, []).append((label, predicted[eligible].mean(axis=0)))
    return signals


def score_candidates(smiles, signals, models):
    descriptions = [describe(s) for s in smiles]
    valid = np.asarray([x is not None for x in descriptions])
    scores = np.full(len(smiles), np.nan)
    if not valid.any() or not signals:
        return scores
    f = np.stack([x[0] for x in descriptions if x is not None])
    v = np.stack([x[1] for x in descriptions if x is not None])
    terms = []
    for label, signal in signals:
        model = models[label]
        residual = (v - f @ model['formula_coef']) @ model['transform']
        terms.append(np.clip(residual, -4., 4.) @ np.clip(signal, -3., 3.) / len(PROPERTIES))
    scores[valid] = np.mean(terms, axis=0)
    return scores


def property_ranks(order, signals, models):
    outcomes = {k: list(order) for k in ('tail', 'agreed_head', 'properties_only')}
    if len(order) < 2 or not signals:
        return outcomes
    scores = score_candidates(order, signals, models)
    if not np.isfinite(scores).all():
        return outcomes
    outcomes['properties_only'] = [order[i] for i in np.argsort(-scores, kind='stable')]
    n = min(12, len(order))
    evidence = np.clip(1.8 * scores[:n], -2., 2.)
    combined = -np.log(np.arange(1., n + 1.)) + evidence
    tail = 1 + np.argsort(-combined[1:], kind='stable')
    outcomes['tail'] = [order[0], *[order[i] for i in tail], *order[n:]]
    outcomes['agreed_head'] = outcomes['tail']
    if len(signals) < 2:
        return outcomes
    limit = min(4, n)
    position = int(np.argmax(combined[:limit]))
    if position == 0:
        return outcomes
    needed = np.log1p(position)
    for signal in signals:
        separate = score_candidates(order[:limit], [signal], models)
        if 1.8 * (separate[position] - separate[0]) <= needed or np.argmax(separate) != position:
            return outcomes
    chosen = order[position]
    others = list(outcomes['tail'])
    others.remove(chosen)
    outcomes['agreed_head'] = [chosen, *others]
    return outcomes
