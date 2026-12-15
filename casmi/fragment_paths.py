"""Compare observed peak pairs against nested candidate fragments."""
import numpy as np

from .edit_localization import fragment_atoms, peaks
from .fragment_evidence import SUPPORTED_ADDUCTS


FIELDS = ['fragment_coverage', 'nested_support', 'conditional_nesting']
MAX_ASSIGNMENTS = 5
MAX_PEAKS = 28


def observed_peaks(row):
    masses, abundance = peaks(row)
    take = np.argsort(-abundance, kind='stable')[:MAX_PEAKS]
    masses = masses[take]
    weights = abundance[take]
    tolerance = np.maximum(.003, masses * 15e-6)
    return masses - SUPPORTED_ADDUCTS[row.adduct], weights, tolerance


def assignments(mass, tol, fragments):
    centroid, likelihood, mask = fragments
    positions = np.zeros((len(mass), MAX_ASSIGNMENTS), dtype=np.uint64)
    scores = np.zeros(positions.shape, dtype=np.float64)
    left = centroid.searchsorted(mass - tol)
    right = centroid.searchsorted(mass + tol, side='right')
    for peak, (lo, hi) in enumerate(zip(left, right)):
        if lo == hi:
            continue
        fit = likelihood[lo:hi] * np.exp(-.5 * ((centroid[lo:hi] - mass[peak]) / tol[peak])**2)
        order = np.argsort(-fit, kind='stable')
        actual = order[np.sort(np.unique(mask[lo:hi][order], return_index=True)[1])][:MAX_ASSIGNMENTS]
        count = len(actual)
        positions[peak, :count] = mask[lo:hi][actual]
        scores[peak, :count] = fit[actual]
    return positions, scores


def spectrum_evidence(smiles, observed):
    fragments = fragment_atoms(smiles)
    if fragments is None or not observed:
        return np.zeros(len(FIELDS))
    values = []
    for mass, weights, tol in observed:
        if len(mass) < 3:
            continue
        masks, belief = assignments(mass, tol, fragments)
        plausible = belief.max(axis=1)
        weight_sum = max(weights.sum(), 1e-8)
        coverage = weights @ plausible / weight_sum
        smaller, larger = np.where((mass[None, :] - mass[:, None]) >= 12)
        a, b = masks[smaller, :, None], masks[larger, None, :]
        nested = (a != 0) & (a != b) & ((a & b) == a)
        independent = belief[smaller, :, None] * belief[larger, None, :]
        path = np.where(nested, independent, 0.).max(axis=(1, 2))
        pair_weights = weights[smaller] * weights[larger]
        total = pair_weights @ path
        feasible = pair_weights @ (plausible[smaller] * plausible[larger])
        values.append([coverage, total / max(pair_weights.sum(), 1e-8), total / max(feasible, 1e-8)])
    return np.mean(values, axis=0) if values else np.zeros(len(FIELDS))
