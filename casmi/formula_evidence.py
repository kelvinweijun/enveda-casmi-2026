"""Compete precursor formula hypotheses using fragment masses and their complements."""
from __future__ import annotations

import re
from functools import lru_cache
from math import prod

import numpy as np

from .chemistry import ATOM_MASSES, PROTON


FEATURES = (
    "mass_abs_ppm", "scan_mass_abs_ppm", "catalog_count", "supported",
    "peak_coverage", "complement_coverage", "high_mz_coverage",
    "specific_coverage", "coverage_above_shifted_null", "replicated_coverage",
)
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M-H]-": -PROTON}
# Coefficients of the conventional DBE bound on hydrogen count.
VALENCE = {"C": 2, "N": 1, "O": 0, "P": 1, "S": 0, "F": -1, "Cl": -1,
           "Br": -1, "I": -1, "B": 1, "Si": 2}
TERM = re.compile(r"([A-Z][a-z]?)([0-9]*)")


@lru_cache(maxsize=48)
def subformula_masses(formula: str):
    parts = TERM.findall(formula)
    if not parts or "".join(symbol + n for symbol, n in parts) != formula:
        return None
    counts = {symbol: int(n or 1) for symbol, n in parts}
    if len(counts) != len(parts) or any(n <= 0 for n in counts.values()):
        return None
    hydrogens = counts.pop("H", 0)
    if not counts or not set(counts) <= VALENCE.keys():
        return None
    if prod(n + 1 for n in counts.values()) * (hydrogens + 1) > 500_000:
        return None

    mass, valence = np.zeros(1), np.zeros(1, dtype=int)
    root_valence = 0
    for element, n in counts.items():
        amounts = np.arange(n + 1)
        mass = (mass[:, None] + amounts * ATOM_MASSES[element]).ravel()
        valence = (valence[:, None] + amounts * VALENCE[element]).ravel()
        root_valence += n * VALENCE[element]
    hydrogen = np.broadcast_to(np.arange(hydrogens + 1), (len(mass), hydrogens + 1))
    # One extra H covers radical fragments and simple rearrangements. The
    # complementary loss check is a separate feature because several losses
    # can accumulate in one spectrum and need not indicate one neutral species.
    allowed = hydrogen <= 3 + valence[:, None]
    complement = hydrogens - hydrogen <= 3 + root_valence - valence[:, None]
    values = mass[:, None] + hydrogen * ATOM_MASSES["H"]
    allowed &= values > 30
    return np.sort(values[allowed]), np.sort(values[allowed & complement])


def _match(masses, values, tolerance):
    if not len(masses):
        return np.zeros(len(values), dtype=bool)
    i = masses.searchsorted(values - tolerance)
    return (i < len(masses)) & (masses[np.minimum(i, len(masses) - 1)] <= values + tolerance)


def _query_scans(rows, peak_count):
    scans = []
    for adduct, precursor, mz, intensity in rows:
        if adduct not in ADDUCT_SHIFT or not np.isfinite(precursor):
            continue
        mz, intensity = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
        keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 35) & (mz < precursor - 2) & (intensity > 0)
        mz, intensity = mz[keep], intensity[keep]
        if not len(mz):
            continue
        top = np.argsort(-intensity, kind="stable")[:peak_count]
        w = np.sqrt(intensity[top])
        scans.append((adduct, precursor, mz[top], w / w.sum()))
    return scans


def formula_features(formulas, masses, counts, rows, center, peak_count=48):
    """Build label-free formula features for a complete candidate window."""
    scans = _query_scans(rows, peak_count)
    results = np.zeros((len(formulas), len(FEATURES)), dtype=float)
    hypotheses = [subformula_masses(formula) for formula in formulas]
    usable = np.array([hypothesis is not None for hypothesis in hypotheses], dtype=bool)
    results[:, 0] = -np.abs(masses / center - 1.0) * 1e6 / 10.0
    results[:, 1] = results[:, 0]
    results[:, 2] = np.log1p(counts)
    results[:, 3] = usable
    if not scans:
        return results
    observed_mass = np.array([precursor - ADDUCT_SHIFT[adduct] for adduct, precursor, _, _ in scans])
    errors = np.abs(masses[:, None] / observed_mass[None, :] - 1) * 1e6
    results[:, 1] = -np.minimum(errors, 100).mean(axis=1) / 10.0

    for i, (adduct, precursor, mz, weights) in enumerate(scans):
        tol = np.maximum(0.003, mz * 15e-6)
        neutral = mz - ADDUCT_SHIFT[adduct]
        supported = np.zeros((len(formulas), len(mz)), dtype=bool)
        complement = np.zeros_like(supported)
        null = np.zeros(len(formulas))
        for j, hypothesis in enumerate(hypotheses):
            if hypothesis is None:
                continue
            supported[j] = _match(hypothesis[0], neutral, tol)
            complement[j] = _match(hypothesis[1], neutral, tol)
            null[j] = sum(_match(hypothesis[0], neutral + shift, tol) @ weights
                          for shift in (-0.173, 0.173)) / 2
        distinguish = ((usable.sum() - supported.sum(axis=0)) / max(1, usable.sum() - 1)
                       if usable.sum() > 1 else np.zeros(len(mz)))
        repeats = [np.any(np.abs(mz[:, None] - other_mz) <= tol[:, None], axis=1)
                   for k, (other, _, other_mz, _) in enumerate(scans) if k != i and adduct == other]
        agreement = np.mean(repeats, axis=0) if repeats else np.zeros(len(mz))
        coverage = supported @ weights
        results[:, 4:] += np.column_stack((
            coverage, complement @ weights, supported @ (weights * mz / precursor),
            supported @ (weights * distinguish), coverage - null, supported @ (weights * agreement),
        ))
    results[:, 4:] /= len(scans)
    return results
