"""Popularity prior.

Between-isomer mistakes dominate the residual error: candidates that share a
formula are often indistinguishable from the spectrum alone, and the compound
somebody actually measured is more often the well-studied one.  The public
notebooks add ``mu * (log1p(substances) + log1p(pubmed))`` to the ranker score
for pool candidates only (generated candidates have no record).

It helped natural products (0.404 -> 0.409 in a public ablation) and hurt on
synthetic libraries, so keep ``mu`` small and switch it off for class-1-like
molecules.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd

from .config import Config


def load_popularity(cfg: Config) -> Dict[str, float]:
    path = cfg.prior.file
    if not cfg.prior.enabled or not path or not os.path.exists(path):
        return {}
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    key_col = next((c for c in ("key", "inchikey14") if c in df.columns), None)
    if key_col is None:
        raise KeyError(f"popularity file needs a 'key' or 'inchikey14' column: {list(df.columns)}")
    if "pop" in df.columns:
        # precomputed log1p(substances) + log1p(pubmed), used as-is
        values = pd.to_numeric(df["pop"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    else:
        value_cols = [c for c in ("substances", "pubmed", "popularity", "count") if c in df.columns]
        if value_cols:
            values = np.zeros(len(df), dtype=np.float64)
            for col in value_cols:
                values += np.log1p(pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy())
        else:
            numeric = df.select_dtypes(include=[np.number])
            values = np.log1p(numeric.fillna(0).to_numpy()).sum(1)
    values = values - values.mean()
    scale = values.std()
    if scale > 1e-9:
        values = values / scale
    return dict(zip(df[key_col].astype(str), values.astype(np.float64)))
