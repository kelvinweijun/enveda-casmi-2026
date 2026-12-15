"""Turn a pseudo test set into ranker training rows.

For every held-out molecule we run the *same* channel scoring as inference and
keep one row per candidate in its mass window, labelled 1 when the candidate is
the truth.  The ``M`` flag records which simulation the row came from so the
ranker can be trained under two class priors (0.30 / 0.60 by default).

Why simulate instead of training on train.parquet directly: the production
distribution is "candidates in an exact-mass window of an unseen molecule", not
"random pairs of spectra and structures".  A ranker trained on random pairs
learns the wrong thing.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .pipeline import Pipeline


def simulate_rows(pipeline: Pipeline, test_df: pd.DataFrame, labels: Dict[str, str],
                  cfg: Config, max_rows_per_molecule: int = 0,
                  class1: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_rows = max_rows_per_molecule or cfg.ranker.rows_per_molecule
    is_class1 = (1 if cfg.validation.mode == "class1" else 0) if class1 is None else int(bool(class1))
    xs, ys, ms = [], [], []
    rng = np.random.RandomState(cfg.seed)
    import time as _time
    t0 = _time.time()
    for molecule_id, group in test_df.groupby("molecule_id", sort=False):
        truth = labels.get(molecule_id)
        if truth is None:
            continue
        if len(xs) and len(xs) % 10 == 0:
            print(f"[simulate] {len(xs)} molecules done (class1={bool(is_class1)}) "
                  f"{_time.time() - t0:.0f}s elapsed", flush=True)
        scored = pipeline.score_molecule(group)
        feats = scored.get("feats")
        cand = scored.get("cand")
        if feats is None or len(cand) == 0:
            continue
        keys = [pipeline.pool.keys[c] for c in cand]
        y = np.array([1 if k == truth else 0 for k in keys], dtype=np.int8)
        if y.sum() == 0:
            continue  # the truth is outside the pool: no ranking row to learn from
        positive = np.flatnonzero(y == 1)
        negative = np.flatnonzero(y == 0)
        if max_rows and len(negative) > max_rows:
            negative = rng.choice(negative, size=max_rows, replace=False)
        keep = np.concatenate([positive, negative])
        xs.append(feats[keep])
        ys.append(y[keep])
        ms.append(np.full(keep.size, is_class1, dtype=np.int8))
    if not xs:
        raise RuntimeError("no ranking rows: the hold-out produced no pool hits")
    X = np.concatenate(xs).astype(np.float32)
    Y = np.concatenate(ys)
    M = np.concatenate(ms)
    print(f"[simulate] {len(X):,} rows, {int(Y.sum()):,} positives "
          f"(class-1-like rows: {int(M.sum()):,})", flush=True)
    return X, Y, M


def evaluate(pipeline: Pipeline, test_df: pd.DataFrame, labels: Dict[str, str],
             k: int = 25, verbose: bool = True) -> dict:
    """MRR@25 of the pipeline on a pseudo test set, with hit-rate diagnostics."""
    from .metric import mrr_at_k

    finals = pipeline.predict_all(test_df, k=k, verbose=verbose)
    from .chemistry import metric_key_cached

    keys_by_molecule: Dict[str, list] = {}
    for molecule_id, smiles_list in finals:
        keys: list = []
        seen = set()
        for s in smiles_list:
            key = metric_key_cached(s)
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
        keys_by_molecule[molecule_id] = keys
    report = pd.DataFrame({"molecule_id": list(labels), "truth": list(labels.values())})
    pred_keys = [keys_by_molecule.get(mid, []) for mid in report.molecule_id]
    truths = list(labels.values())
    mrr = mrr_at_k(pred_keys, truths, k=k)
    ranks = []
    for keys, truth in zip(pred_keys, truths):
        rank = 0
        for i, key in enumerate(keys, start=1):
            if key == truth:
                rank = i
                break
        ranks.append(rank)
    report["rank"] = ranks
    report["rr"] = report["rank"].map(lambda r: 1.0 / r if r else 0.0)
    summary = {
        "mrr": mrr,
        "hit_rate": float((report["rank"] > 0).mean()),
        "top1": float((report["rank"] == 1).mean()),
        "median_rank": float(report.loc[report["rank"] > 0, "rank"].median()) if (report["rank"] > 0).any() else 0.0,
        "n_molecules": len(report),
    }
    if verbose:
        print(f"[validation] MRR@{k}={summary['mrr']:.4f} "
              f"hit={summary['hit_rate']:.3f} top1={summary['top1']:.3f} "
              f"n={summary['n_molecules']}", flush=True)
    return {"summary": summary, "report": report}
