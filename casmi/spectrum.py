"""Peak pre-processing shared by every channel.

Library spectra and query spectra must be cleaned *identically* or the entropy
similarity is meaningless.  Cleaning is query independent (floor, top-k,
intensity power, L1 normalisation, entropy re-weighting), so the library is
cleaned once at index time and queries are cleaned on the fly.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:  # numba is a large speed-up (400M peaks) but the package must still import without it
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - environment without numba
    HAVE_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn

    def prange(*args):  # type: ignore[misc]
        return range(*args)


@njit(cache=True, fastmath=True)
def clean_peaks(mz, inten, floor, topk, power, ent_weight):
    """Floor -> top-k -> intensity power -> L1 -> optional entropy re-weighting."""
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if inten[i] > mx:
            mx = inten[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    thr = floor * mx
    count = 0
    for i in range(n):
        if inten[i] >= thr:
            count += 1
    idx = np.empty(count, np.int64)
    j = 0
    for i in range(n):
        if inten[i] >= thr:
            idx[j] = i
            j += 1
    if count > topk:
        vals = np.empty(count, np.float32)
        for i in range(count):
            vals[i] = inten[idx[i]]
        order = np.argsort(vals)[count - topk:]
        keep = np.empty(topk, np.int64)
        for i in range(topk):
            keep[i] = idx[order[i]]
        keep.sort()
        idx = keep
        count = topk

    om = np.empty(count, np.float32)
    oi = np.empty(count, np.float32)
    total = 0.0
    for i in range(count):
        om[i] = mz[idx[i]]
        v = inten[idx[i]] ** power
        oi[i] = v
        total += v
    if total > 0:
        for i in range(count):
            oi[i] /= total
    if ent_weight:
        entropy = 0.0
        for i in range(count):
            if oi[i] > 0:
                entropy -= oi[i] * np.log(oi[i])
        if entropy < 3.0:  # low-entropy spectra get sharper, following Li et al. 2021
            w = 0.25 + 0.25 * entropy
            s2 = 0.0
            for i in range(count):
                oi[i] = oi[i] ** w
                s2 += oi[i]
            if s2 > 0:
                for i in range(count):
                    oi[i] /= s2
    return om, oi


def clean(mz: np.ndarray, inten: np.ndarray, *, floor: float = 0.002, topk: int = 256,
          power: float = 1.0, ent_weight: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    mz = np.ascontiguousarray(mz, dtype=np.float32)
    inten = np.ascontiguousarray(inten, dtype=np.float32)
    return clean_peaks(mz, inten, floor, topk, power, ent_weight)


def merge_spectra(spectra: Sequence[Tuple[np.ndarray, np.ndarray]],
                  mz_tol: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse the peaks of one molecule's spectra (different CEs / adducts).

    Peaks within ``mz_tol`` are collapsed onto the most intense member; every
    spectrum is re-normalised first so a single noisy run cannot dominate.
    """
    mzs: List[np.ndarray] = []
    ins: List[np.ndarray] = []
    for mz, inten in spectra:
        mz = np.asarray(mz, dtype=np.float64)
        inten = np.asarray(inten, dtype=np.float64)
        if mz.size == 0:
            continue
        peak = inten.max()
        if peak > 0:
            inten = inten / peak
        mzs.append(mz)
        ins.append(inten)
    if not mzs:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mz = np.concatenate(mzs)
    inten = np.concatenate(ins)
    order = np.argsort(mz, kind="mergesort")
    mz, inten = mz[order], inten[order]
    keep = np.ones(mz.size, dtype=bool)
    for i in range(1, mz.size):
        if mz[i] - mz[i - 1] < mz_tol:
            if inten[i] >= inten[i - 1]:
                keep[i - 1] = False
            else:
                keep[i] = False
    return mz[keep].astype(np.float32), inten[keep].astype(np.float32)


def peaks_for_model(mz, inten, precursor_mz: float, *, max_peaks: int = 128,
                    floor: float = 1e-3, win: float = 50.0, per_win: int = 8):
    """Peak selection for the spectrum->fingerprint network.

    Windowed selection keeps the low-mass backbone of the spectrum instead of
    letting a handful of intense high-mass peaks crowd everything out.
    """
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)
    if mz.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = mz <= precursor_mz + 1.5          # drop peaks above the precursor + 2 Da (host cleaning)
    mz, inten = mz[keep], inten[keep]
    if mz.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    peak = inten.max()
    if peak <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = inten >= floor * peak
    mz, inten = mz[keep], inten[keep]
    if mz.size > max_peaks:
        order = np.argsort(-inten)
        bucket = (mz // win).astype(np.int64)
        seen = {}
        selected = []
        for i in order:
            b = bucket[i]
            c = seen.get(b, 0)
            if c < per_win:
                seen[b] = c + 1
                selected.append(i)
        selected = np.asarray(selected)
        if selected.size > max_peaks:
            selected = selected[np.argsort(-inten[selected])[:max_peaks]]
        elif selected.size < max_peaks:
            rest = np.asarray([i for i in order if i not in set(selected.tolist())])
            need = max_peaks - selected.size
            if rest.size:
                selected = np.concatenate([selected, rest[:need]])
        mz, inten = mz[selected], inten[selected]
    order = np.argsort(mz)
    mz, inten = mz[order], inten[order]
    value = np.sqrt(inten / inten.max())
    return mz.astype(np.float32), value.astype(np.float32)


def aggregate_spectra(group) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Rows of a molecule group -> list of (mz, intensity) arrays."""
    out = []
    for row in group.itertuples():
        out.append((np.asarray(row.ms2_mzs, dtype=np.float64),
                    np.asarray(row.ms2_normalized_intensities, dtype=np.float64)))
    return out
