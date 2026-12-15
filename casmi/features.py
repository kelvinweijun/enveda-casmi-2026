"""The ranker feature matrix.

One row per (molecule, candidate).  The public notebooks use ~31 features; the
block below reproduces them and adds the popularity prior as a feature so the
model can learn when to ignore it.

Feature families
----------------
lib    direct library entropy similarity (class-1 evidence)
analog mass-shifted analog similarity + candidate/analog Tanimoto (class-2 evidence)
fp     spectrum->fingerprint log-odds  f . z  (structure evidence)
frag   MetFrag-lite explainability (isomer evidence - the one the discussion
       threads say actually separates same-formula isomers)
cross  agreement between the channels, which is where the fusion wins
pop    PubChem/PubMed popularity prior (optional)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES: List[str] = [
    # library (5)
    "lib", "lib_rank", "lib_max", "lib_gap", "lib_hit",
    # analog (9)
    "analog", "analog_rank", "analog_max", "analog_gap",
    "analog_weighted", "tan_best", "tan_top", "tan_mean", "analog_top_sim",
    # pool size (1)
    "log_ncand",
    # fingerprint logits (7)
    "fp_raw", "fp_z", "fp_rank", "fp_gap", "fp_norm", "fp_norm_rank", "fp_is_argmax",
    # fragmentation (4)
    "frag", "frag_rank", "frag_gap", "frag_z",
    # cross-channel agreement (6)
    "lib_x_fp", "analog_x_fp", "agree_lib", "agree_analog", "agree_lib_scaled", "corr_lib_fp",
    # popularity prior (1)
    "pop",
]
N_FEATURES = len(FEATURE_NAMES)


def _rank_norm(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size)
    return (ranks / max(1, values.size - 1)).astype(np.float32)


def _z(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    std = values.std()
    if std < 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - values.mean()) / std).astype(np.float32)


def tanimoto_matrix(cand_bits: np.ndarray, analog_bits: np.ndarray) -> np.ndarray:
    if cand_bits.size == 0 or analog_bits.size == 0:
        return np.zeros((cand_bits.shape[0], 0), dtype=np.float32)
    cf = cand_bits.astype(np.float32)
    af = analog_bits.astype(np.float32)
    cs = cf.sum(1)
    asum = af.sum(1)
    inter = cf @ af.T
    return (inter / (cs[:, None] + asum[None, :] - inter + 1e-9)).astype(np.float32)


def build_features(cand_bits: np.ndarray,
                   lib_scores: np.ndarray,
                   analog: Sequence[Tuple[int, float]],
                   frag_scores: np.ndarray,
                   fp_logits: Optional[np.ndarray],
                   popularity: Optional[np.ndarray] = None,
                   sim_power: float = 4.0) -> np.ndarray:
    n = cand_bits.shape[0]
    if n == 0:
        return np.zeros((0, N_FEATURES), dtype=np.float32)

    lv = np.asarray(lib_scores, dtype=np.float32)
    lv_max = float(lv.max()) if n else 0.0

    # --- analog channel: pairs are (position inside cand, similarity) --------
    analog_bits = np.zeros((0, cand_bits.shape[1]), dtype=np.uint8)
    analog_sims = np.zeros(0, dtype=np.float32)
    if len(analog):
        pairs = [(int(p), float(s)) for p, s in analog if 0 <= int(p) < n]
        if pairs:
            analog_bits = cand_bits[np.asarray([p for p, _ in pairs], dtype=np.int64)]
            analog_sims = np.asarray([s for _, s in pairs], dtype=np.float32)

    if analog_sims.size:
        tan = tanimoto_matrix(cand_bits, analog_bits)
        weights = np.clip(analog_sims, 0, None)
        powered = weights ** sim_power
        analog_weighted = (tan * powered[None, :]).max(1)
        tan_best = tan.max(1)
        tan_top = tan[:, 0]
        analog_one = (tan * weights[None, :]).max(1)
        tan_mean = (tan * powered[None, :]).sum(1) / (powered.sum() + 1e-9)
        analog_top = float(weights[0])
        analog_val = analog_weighted
    else:
        tan_best = tan_top = tan_mean = analog_one = analog_weighted = np.zeros(n, np.float32)
        analog_top = 0.0
        analog_val = np.zeros(n, np.float32)
    analog_max = float(analog_val.max()) if n else 0.0

    # --- fingerprint logits ---------------------------------------------------
    if fp_logits is not None:
        width = cand_bits.shape[1]
        z = np.asarray(fp_logits, dtype=np.float32)
        if z.size < width:      # network predicts Morgan bits only -> MACCS columns are inert
            z = np.concatenate([z, np.zeros(width - z.size, np.float32)])
        elif z.size > width:
            z = z[:width]
        raw = cand_bits.astype(np.float32) @ z
        normed = raw / np.sqrt(np.maximum(cand_bits.astype(np.float32).sum(1), 1.0))
        fp_features = [raw, _z(raw), _rank_norm(raw), raw - raw.max(),
                       _z(normed), _rank_norm(normed),
                       (raw == raw.max()).astype(np.float32)]
        mr = _rank_norm(raw)
    else:
        fp_features = [np.zeros(n, np.float32)] * 7
        mr = np.zeros(n, np.float32)

    # --- fragmentation --------------------------------------------------------
    fr = np.asarray(frag_scores, dtype=np.float32) if frag_scores is not None else np.zeros(n, np.float32)
    frag_features = [fr, _rank_norm(fr), fr - (fr.max() if n else 0.0), _z(fr)]

    # --- cross channel agreement ---------------------------------------------
    lib_rank = _rank_norm(lv)
    best_lib = int(np.argmax(lv)) if n and lv_max > 0 else -1
    best_analog = int(np.argmax(analog_val)) if n and analog_max > 0 else -1
    agree_lib = float(1.0 - mr[best_lib]) if best_lib >= 0 else 0.0
    agree_analog = float(1.0 - mr[best_analog]) if best_analog >= 0 else 0.0
    corr = float(np.corrcoef(lv, -mr)[0, 1]) if n > 1 and lv.std() > 1e-9 and mr.std() > 1e-9 else 0.0
    if not np.isfinite(corr):
        corr = 0.0
    cross = [
        lv * (1.0 - mr), analog_val * (1.0 - mr),
        np.full(n, agree_lib, np.float32), np.full(n, agree_analog, np.float32),
        np.full(n, agree_lib * lv_max, np.float32), np.full(n, corr, np.float32),
    ]

    pop = np.asarray(popularity, dtype=np.float32) if popularity is not None else np.zeros(n, np.float32)
    if pop.shape[0] != n:
        pop = np.zeros(n, np.float32)

    matrix = np.column_stack([
        lv, lib_rank, np.full(n, lv_max, np.float32), lv - lv_max, (lv > 0).astype(np.float32),
        analog_val, _rank_norm(analog_val), np.full(n, analog_max, np.float32),
        analog_val - analog_max, analog_one, tan_best, tan_top, tan_mean,
        np.full(n, analog_top, np.float32),
        np.full(n, np.log(max(n, 1)), np.float32),
        *fp_features, *frag_features, *cross, pop,
    ]).astype(np.float32)
    assert matrix.shape[1] == N_FEATURES, (matrix.shape, N_FEATURES)
    return matrix
