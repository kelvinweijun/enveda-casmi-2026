"""Spectral (dis)similarities: entropy similarity for retrieval, cosine for cheap
fallbacks, and the mass-shifted variant that powers analog propagation.

The library search is the class-1 channel: on a class-1 hold-out the entropy
similarity reaches ~0.92-0.93 MRR@25, which is why a pure library submission
scores ~0.151 on the public leaderboard.
"""
from __future__ import annotations

import numpy as np

from .spectrum import HAVE_NUMBA, clean_peaks, njit, prange


@njit(cache=True, fastmath=True)
def entropy_similarity(qmz, qp, cmz, cp, tol):
    """Weighted spectral entropy similarity in [0, 1] (Li et al. 2021).

    Both inputs are cleaned L1-normalised probability vectors.  Peaks within
    ``tol`` Da are aligned into one bin before the joint entropy is formed.
    """
    i = 0
    j = 0
    n = len(qmz)
    m = len(cmz)
    sa = 0.0
    for x in range(n):
        if qp[x] > 0:
            sa -= qp[x] * np.log(qp[x])
    sb = 0.0
    for x in range(m):
        if cp[x] > 0:
            sb -= cp[x] * np.log(cp[x])
    buf = np.empty(n + m, np.float64)
    b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol:
            buf[b] = qp[i]
            i += 1
            b += 1
        elif d > tol:
            buf[b] = cp[j]
            j += 1
            b += 1
        else:
            buf[b] = qp[i] + cp[j]
            i += 1
            j += 1
            b += 1
    while i < n:
        buf[b] = qp[i]
        i += 1
        b += 1
    while j < m:
        buf[b] = cp[j]
        j += 1
        b += 1
    sab = 0.0
    total = 0.0
    for x in range(b):
        total += buf[x]
    if total <= 0:
        return 0.0
    for x in range(b):
        v = buf[x] / total
        if v > 0:
            sab -= v * np.log(v)
    return 1.0 - (2.0 * sab - sa - sb) / np.log(4.0)


@njit(cache=True, fastmath=True)
def cosine_similarity(qmz, qp, cmz, cp, tol):
    """Modified cosine (peak-matched dot product), a cheaper fallback."""
    i = 0
    j = 0
    n = len(qmz)
    m = len(cmz)
    matched = 0.0
    qa = 0.0
    cb = 0.0
    for x in range(n):
        qa += qp[x] * qp[x]
    for x in range(m):
        cb += cp[x] * cp[x]
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            matched += qp[i] * cp[j]
            i += 1
            j += 1
    if qa <= 0 or cb <= 0:
        return 0.0
    return matched / np.sqrt(qa * cb)


@njit(cache=True, fastmath=True)
def _shifted(cmz, shift):
    out = np.empty(len(cmz), np.float32)
    for i in range(len(cmz)):
        out[i] = cmz[i] + shift
    return out


@njit(cache=True, fastmath=True)
def entropy_similarity_shift(qmz, qp, cmz, cp, tol, shift):
    """max(direct, mass-shifted) entropy similarity - the analog channel."""
    direct = entropy_similarity(qmz, qp, cmz, cp, tol)
    if -0.001 < shift < 0.001:
        return direct
    shifted = _shifted(cmz, shift)
    other = entropy_similarity(qmz, qp, shifted, cp, tol)
    return direct if direct > other else other


# ---------------------------------------------------------------- search loops
@njit(cache=True, fastmath=True, parallel=HAVE_NUMBA)
def search_scores(qmz, qp, cand, offsets, allmz, allinten, tol, floor, topk, power, ent_weight, mode):
    """Score every candidate index in ``cand`` against one cleaned query.

    mode 0 = entropy similarity, 1 = modified cosine.
    """
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]
        a = offsets[c]
        b = offsets[c + 1]
        if b <= a:
            continue
        cm, cp = clean_peaks(allmz[a:b], allinten[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0:
            continue
        if mode == 0:
            out[k] = entropy_similarity(qmz, qp, cm, cp, tol)
        else:
            out[k] = cosine_similarity(qmz, qp, cm, cp, tol)
    return out


@njit(cache=True, fastmath=True, parallel=HAVE_NUMBA)
def search_scores_shifted(qmz, qp, cand, shifts, offsets, allmz, allinten, tol,
                          floor, topk, power, ent_weight, mode):
    """Same as :func:`search_scores` but each candidate carries a mass shift."""
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]
        a = offsets[c]
        b = offsets[c + 1]
        if b <= a:
            continue
        cm, cp = clean_peaks(allmz[a:b], allinten[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0:
            continue
        shift = shifts[k]
        if mode == 1:
            sm = _shifted(cm, shift)
            out[k] = cosine_similarity(qmz, qp, sm, cp, tol)
        elif -0.001 < shift < 0.001:
            out[k] = entropy_similarity(qmz, qp, cm, cp, tol)
        else:
            sm = _shifted(cm, shift)
            direct = entropy_similarity(qmz, qp, cm, cp, tol)
            other = entropy_similarity(qmz, qp, sm, cp, tol)
            out[k] = direct if direct > other else other
    return out
