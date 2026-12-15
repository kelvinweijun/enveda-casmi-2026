"""Learn which high-resolution fragment and neutral-loss bins predict structural features."""
from pathlib import Path

import numpy as np
from scipy import sparse

from .analogue_neighborhood import DIM, encode_spectra
from .fingerprint_agreement import structure_bits
from .isomer_disagreement import formula
from .pubchem_spectral_search import score_matrix

POLARITIES = {'positive': '[M+H]+', 'negative': '[M-H]-'}
N_BITS = 4096


def bit_matrix(smiles):
    features = [structure_bits(s) for s in smiles]
    row_lengths = np.asarray([len(bits) for bits in features])
    indices = np.concatenate(features)
    return sparse.csr_matrix((np.ones(len(indices), dtype=np.float32), indices,
                              np.r_[0, np.cumsum(row_lengths)]), shape=(len(features), N_BITS))


def fit_map(bank, molecules, precursor, *, formulas=None):
    """Measure peak/bit associations relative to the supplied formula or a coarse precursor-mass stratum."""
    events = bank.tocsr(copy=True)
    events.eliminate_zeros()
    events.data.fill(1.)
    freq = np.bincount(events.indices, minlength=DIM)
    bins = np.flatnonzero(freq >= 12)
    # Product, loss, and their two shifted grids have equal representation.
    keep = []
    for group in np.array_split(np.arange(DIM), 4):
        available = bins[(bins >= group[0]) & (bins <= group[-1])]
        keep.extend(available[np.argsort(-freq[available], kind='stable')[:5000]])
    bins = np.sort(keep).astype(np.int32)
    if formulas is None:
        partition = np.searchsorted([200., 300., 400., 550., 750.], precursor)
        marginal = (np.asarray(molecules.sum(axis=0)).ravel() + .5) / (len(precursor) + 1.)
        priors = []
        for level in range(6):
            selected = partition == level
            priors.append((np.asarray(molecules[selected].sum(axis=0)).ravel() + 32. * marginal) / (selected.sum() + 32.))
        priors = np.stack(priors).astype(np.float32)
        n_strata = len(priors)
    else:
        _, partition, sizes = np.unique(formulas, return_inverse=True, return_counts=True)
        if len(partition) != molecules.shape[0] or np.min(sizes) < 2:
            raise ValueError('Formula-conditioned fitting requires at least two distinct molecules per formula')
        n_strata = len(sizes)
    strata = sparse.csr_matrix((np.ones(len(partition), np.float32), (np.arange(len(partition)), partition)),
                               shape=(len(partition), n_strata))
    if formulas is not None:
        priors = sparse.diags((1. / sizes).astype(np.float32)) @ (strata.T @ molecules)
    transpose = events[:, bins].T.tocsr()
    rows, cols, values = [], [], []
    for start in range(0, len(bins), 128):
        batch = transpose[start:start + 128]
        observed = (batch @ molecules).toarray()
        counts = batch @ strata
        expected = counts.toarray() @ priors if formulas is None else (counts @ priors).toarray()
        lift = np.clip(np.log((observed + 3.) / (expected + 3.)), 0., 3.)
        support = np.clip(((observed - expected) / np.sqrt(expected + 2.) - 2.) / 4., 0., 1.)
        association = lift * support * np.sqrt(observed / (observed + 8.))
        association[observed < 5.] = 0.
        for j, weight in enumerate(association):
            selected = np.flatnonzero(weight > 0.)
            top = selected[np.argsort(-weight[selected], kind='stable')[:48]]
            rows.extend([int(bins[start + j])] * len(top))
            cols.extend(top)
            values.extend(weight[top])
    return sparse.csr_matrix((np.asarray(values, np.float32), (rows, cols)), shape=(DIM, N_BITS))


def predict(query, models):
    """Give each observed adduct one vote after combining its qualifying experimental scans."""
    observations = {}
    for name, adduct in POLARITIES.items():
        scans = query.loc[query.adduct.eq(adduct)].reset_index(drop=True)
        if scans.empty:
            continue
        features = encode_spectra(scans[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                                  .itertuples(index=False, name=None))
        bit_values = (features @ models[name]).toarray()
        norms = np.linalg.norm(bit_values, axis=1)
        bit_values /= np.maximum(norms[:, None], 1.e-10)
        for mid, positions in scans.groupby('molecule_id', sort=False).indices.items():
            use = positions[norms[positions] > 0.]
            if len(use):
                observations.setdefault(mid, []).append(bit_values[use].mean(axis=0))
    return {mid: np.stack(values) for mid, values in observations.items()}


def load_models(directory):
    return {name: sparse.load_npz(Path(directory) / (name + '.npz')) for name in POLARITIES}


def corroborated_head(order, posterior, diagnostic):
    """Move an isomer ahead when both models independently prefer it by a clear margin."""
    if len(order) < 2 or posterior is None or diagnostic is None:
        return list(order)
    limit = min(12, len(order))
    fingerprints = [structure_bits(s) for s in order[:limit]]
    head_formula = formula(order[0])
    slots = [i for i in range(min(4, limit)) if head_formula and formula(order[i]) == head_formula]
    if len(slots) < 2:
        return list(order)
    choices = []
    for model in (posterior, diagnostic):
        scores = score_matrix(fingerprints, model)
        finite = np.isfinite(scores)
        if not np.all(finite[slots]):
            return list(order)
        winner = slots[np.argmax(scores[slots])]
        margin = scores[winner] - scores[0]
        if winner == 0 or margin <= max(1.e-7, .75 * np.std(scores[finite])):
            return list(order)
        choices.append(winner)
    if choices[0] != choices[1]:
        return list(order)
    winner = choices[0]
    return [order[winner], *order[:winner], *order[winner + 1:]]
