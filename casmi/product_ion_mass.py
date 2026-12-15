"""Recover precursor-mass information from the residual precursor and small neutral losses in MS/MS."""
import numpy as np

from .chemistry import PROTON, formula_mass

SHIFTS = {'[M+H]+': PROTON, '[M-H]-': -PROTON}
LOSSES = np.asarray([formula_mass(f) for f in
                     ('H2O', 'H3N', 'CO', 'CO2', 'CH2O', 'CH4O', 'C2H4', 'C2H4O', 'CH2O2', 'H4O2')])


def product_evidence(adduct, precursor, mz, intensity, decoy=False):
    """Return two independent estimates of the precursor correction, in neutral-mass ppm."""
    features = np.zeros(2)
    if adduct not in SHIFTS or not np.isfinite(precursor) or precursor < 30.:
        return features, 0, False
    m, w = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    if m.shape != w.shape or not m.size:
        return features, 0, False
    usable = np.isfinite(m) & np.isfinite(w) & (w > 0) & (m > 5.)
    if not usable.any():
        return features, 0, False
    m, w = m[usable], w[usable]
    w = w / w.max()
    order = np.argsort(m)
    m, w = m[order], w[order]
    losses = np.r_[0., LOSSES] + (.037 if decoy else 0.)
    expected = precursor - losses
    right = np.searchsorted(m, expected).clip(0, len(m) - 1)
    left = np.maximum(right - 1, 0)
    idx = np.where(np.abs(m[left] - expected) <= np.abs(m[right] - expected), left, right)
    err = m[idx] - expected
    good = (expected > 10.) & (np.abs(err) <= np.maximum(.0018, expected * 16.e-6)) & (w[idx] >= .012)
    residual = np.clip(err / (precursor - SHIFTS[adduct]) * 1.e6, -15., 15.)
    parent = bool(good[0])
    if parent:
        features[0] = residual[0] * min(1., np.sqrt(w[idx[0]] / .06))
    n = int(good[1:].sum())
    if n:
        features[1] = np.median(residual[1:][good[1:]]) * min(1., n / 2.)
    return features, n, parent


def fit_blend(features, target):
    """Fit a robust convex combination of the original precursor and the two reconstructions."""
    from scipy.optimize import minimize
    X = np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    def loss(weights):
        residual = np.abs(X @ weights - y)
        return np.mean(np.where(residual < 2., .5 * residual ** 2, 2. * residual - 2.)) + .002 * weights @ weights
    model = minimize(loss, [.25, .25], method='SLSQP', bounds=[(0., 1.)] * 2,
                     constraints=[{'type': 'ineq', 'fun': lambda w: 1. - w.sum()}])
    if not model.success:
        raise ValueError('Could not fit the convex mass reconstruction')
    return model.x


def corrected_measurements(query, neutral, weights, decoy=False):
    corrections = []
    for row in query.itertuples():
        evidence, _, _ = product_evidence(row.adduct, row.precursor_mz, row.ms2_mzs,
                                          row.ms2_normalized_intensities, decoy=decoy)
        corrections.append(evidence @ weights.get(row.adduct, [0., 0.]))
    return np.asarray(neutral) * (1. + 1.e-6 * np.asarray(corrections))
