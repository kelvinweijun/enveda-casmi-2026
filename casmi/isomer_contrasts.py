"""Learn paired changes in fragmentation and atom-pair distances between measured isomers."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import cholesky, solve_triangular
from sklearn.utils.extmath import randomized_svd

from .analogue_neighborhood import BLOCK
from .structural_properties import spectral_matrix

GENERATORS = {'atom_pair': rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512, maxDistance=12),
              'morgan': rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)}


@lru_cache(maxsize=24000)
def representation(smiles, kind):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(512, dtype=np.float32)
    counts = np.log1p(GENERATORS[kind].GetCountFingerprintAsNumPy(mol).astype(np.float32))
    return counts / max(1., np.linalg.norm(counts))


def feature_bins(spectra, train, per_block=192):
    counts = np.bincount(spectra[train].indices, minlength=4 * BLOCK)
    selected = []
    for offset in range(0, 4 * BLOCK, BLOCK):
        observed = np.flatnonzero(counts[offset:offset + BLOCK] >= 8) + offset
        selected.extend(observed[np.argsort(-counts[observed], kind='stable')[:per_block]])
    return np.asarray(sorted(selected), dtype=int)


def pairs(metadata):
    """Compare peers measured in the same library, polarity, instrument, and nearby energy."""
    records = []
    for _, indices in metadata.groupby(['formula','collection','instrument'], observed=True, sort=False).indices.items():
        if len(indices) < 2:
            continue
        pool = []
        for i, j in combinations(indices, 2):
            if metadata.group.iat[i] == metadata.group.iat[j]:
                continue
            ei, ej = metadata.energy.iat[i], metadata.energy.iat[j]
            if np.isfinite(ei) != np.isfinite(ej):
                continue
            gap = abs(ei - ej) if np.isfinite(ei) else 0.
            if gap <= 8.:
                pool.append((gap, i, j))
        counts = {}
        for gap, i, j in sorted(pool):
            if counts.get(i, 0) < 3 and counts.get(j, 0) < 3:
                records.append((i, j))
                counts[i] = counts.get(i, 0) + 1
                counts[j] = counts.get(j, 0) + 1
    return np.asarray(records, dtype=int).reshape(-1, 2)


def canonical_axes(X, Y, training_pairs):
    a, b = training_pairs.T
    dx = (X[a] - X[b]).toarray()
    dy = Y[a] - Y[b]
    good = (np.linalg.norm(dx, axis=1) > 1.e-5) & (np.linalg.norm(dy,axis=1) > 1.e-5)
    dx, dy = dx[good], dy[good]
    if len(dx) < 150:
        raise ValueError('Too few experimental isomer pairs to train a model')
    dx /= np.linalg.norm(dx, axis=1)[:,None]
    dy /= np.linalg.norm(dy, axis=1)[:,None]
    xx, yy, xy = dx.T @ dx, dy.T @ dy, dx.T @ dy
    for matrix in (xx, yy):
        matrix.flat[::len(matrix) + 1] += np.trace(matrix) / len(matrix) * 1.5
    lx, ly = cholesky(xx, lower=True), cholesky(yy, lower=True)
    whiten = solve_triangular(lx, xy, lower=True)
    whiten = solve_triangular(ly, whiten.T, lower=True).T
    left, singular, right = randomized_svd(whiten, n_components=48, n_iter=5, random_state=261210)
    sx = solve_triangular(lx.T, left, lower=False)
    sy = solve_triangular(ly.T, right.T, lower=False)
    # Estimate the centre once per participating training structure.
    used = np.unique(training_pairs)
    xmean = np.asarray(X[used].mean(axis=0)).reshape(-1)
    return dict(spectral_axis=(sx * singular).astype(np.float32), structural_axis=sy.astype(np.float32),
                spectral_center=xmean.astype(np.float32))


def project_spectra(bank, model):
    X = spectral_matrix(bank, model['bins'])
    return X @ model['spectral_axis'] - model['spectral_center'] @ model['spectral_axis']


def margins(projected, chem, pair):
    a, b = pair.T
    diff = chem[a] - chem[b]
    fa = (projected[a] * diff).sum(axis=1)
    fb = (projected[b] * diff).sum(axis=1)
    # First half uses the A spectrum, second half the B spectrum.
    return np.r_[fa, -fb], fa - fb
