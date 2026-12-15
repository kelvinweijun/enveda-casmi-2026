"""Compare fragment intensities measured at two ordered collision energies."""
from dataclasses import dataclass

import numpy as np

from .reference_consensus import raw_peaks, signature
from .spectrum import clean_peaks, njit


@dataclass
class Scan:
    energy: float
    precursor: float
    mz: np.ndarray
    intensity: np.ndarray
    signature: bytes


def scan(energy, precursor, mz, intensity):
    mz, intensity = raw_peaks(mz, intensity)
    keep = (mz >= 30.) & (mz < precursor - 1.5)
    masses, amplitudes = clean_peaks(mz[keep], intensity[keep], .01, 80, 1., False)
    if len(masses) < 4:
        return None
    amplitudes /= amplitudes.max()
    return Scan(energy, precursor, masses, amplitudes, signature(mz, intensity))


@njit(cache=True)
def align(mz_a, mz_b, tolerance):
    """Merge two sorted centroid arrays; each peak participates in at most one match."""
    left = np.full(len(mz_a) + len(mz_b), -1, np.int32)
    right = np.full_like(left, -1)
    i = j = k = 0
    while i < len(mz_a) or j < len(mz_b):
        if i < len(mz_a) and j < len(mz_b) and abs(mz_a[i] - mz_b[j]) <= tolerance:
            # When two neighbors share a tolerance window, take the closer one.
            gap = abs(mz_a[i] - mz_b[j])
            if i + 1 < len(mz_a) and abs(mz_a[i + 1] - mz_b[j]) < gap:
                left[k] = i
                i += 1
            elif j + 1 < len(mz_b) and abs(mz_a[i] - mz_b[j + 1]) < gap:
                right[k] = j
                j += 1
            else:
                left[k], right[k] = i, j
                i += 1
                j += 1
        elif j == len(mz_b) or (i < len(mz_a) and mz_a[i] < mz_b[j]):
            left[k] = i
            i += 1
        else:
            right[k] = j
            j += 1
        k += 1
    return left[:k], right[:k]


def profile(low, high, tolerance=.015):
    if high.energy - low.energy < 15.:
        raise ValueError('A fragment profile needs distinct low and high energy measurements')
    a, b = align(low.mz, high.mz, tolerance)
    has_a, has_b = a >= 0, b >= 0
    mass = np.zeros(len(a))
    lo = np.zeros_like(mass)
    hi = np.zeros_like(mass)
    mass[has_a], lo[has_a] = low.mz[a[has_a]], low.intensity[a[has_a]]
    mass[has_b] += high.mz[b[has_b]]
    hi[has_b] = high.intensity[b[has_b]]
    mass /= has_a.astype(float) + has_b
    total = lo + hi
    # Square-root abundance reduces domination by a single fragment. The energy
    # fraction describes its shape independently of total response.
    weight = np.sqrt(total)
    order = np.argsort(mass, kind='stable')
    return mass[order], (weight / np.linalg.norm(weight))[order], (hi / total)[order]


@njit(cache=True)
def compare(qmz, qw, qfraction, rmz, rw, rfraction, tolerance=.015):
    a, b = align(qmz, rmz, tolerance)
    pooled = ordered = reversed_energy = 0.
    shared = 0
    for i, j in zip(a, b):
        if i >= 0 and j >= 0:
            weight = qw[i] * rw[j]
            pooled += weight
            ordered += weight * (1. - abs(qfraction[i] - rfraction[j]))
            reversed_energy += weight * (1. - abs(qfraction[i] + rfraction[j] - 1.))
            shared += 1
    return pooled, ordered, reversed_energy, shared
