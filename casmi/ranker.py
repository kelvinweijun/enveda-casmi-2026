"""The ranker: an ensemble of gradient-boosted trees over the feature matrix.

Two ideas from the public notebooks are baked in:

* **two class priors** - class 1 and class 2 behave differently, so the same
  rows are re-weighted at 0.30 / 0.60 and the predictions are averaged.  This
  hedges the class-1 / class-2 trade-off.
* **seed bagging** - retraining the same GBDT with a different seed moves a
  hold-out by up to +/-0.007 MRR, so average over seeds instead of trusting one.

Training rows come from a *simulated* ranking task on a hold-out (see
``casmi.validation``): for every molecule, the candidates in its mass window
are labelled 1/0 against the truth.  Class-1-like rows come from molecules
whose spectra stay in the library; class-2-like rows from molecules whose
spectra were purged.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .features import FEATURE_NAMES


def joblib_load(path: str):
    """joblib.load with cross-numpy RandomState/Generator pickle compatibility.

    Models trained on Kaggle (numpy 2.x) pickle generators by class reference
    with a state format numpy 1.x rejects.  During the load window PCG64 is
    swapped for a lenient subclass (state swallowed - it is never used at
    predict time) and numpy's pickle ctors are taught to accept class/instance
    inputs; everything is restored afterwards so ``np.default_rng`` elsewhere
    is unaffected.
    """
    import numpy as np
    import numpy.random._pcg64 as np_pcg
    import numpy.random._pickle as np_pick

    real = np_pcg.PCG64

    class _PCG64Compat(real):  # type: ignore[misc, valid-type]
        def __setstate__(self, state):
            try:
                real.__setstate__(self, state)
            except Exception:
                pass

    if not getattr(np_pick, "_casmi_compat", False):
        orig_bit = np_pick.__bit_generator_ctor
        orig_gen = np_pick.__generator_ctor

        def _bit_ctor(*args):
            if args and isinstance(args[0], type):
                return args[0]()
            return orig_bit(*args)

        def _gen_ctor(*args):
            if args and isinstance(args[0], str):
                return orig_gen(*args)
            if args and isinstance(args[0], type):
                return orig_gen(args[0]())
            if args and hasattr(args[0], "random_raw"):
                return np.random.Generator(args[0])
            return orig_gen(*args)

        np_pick.__bit_generator_ctor = _bit_ctor
        np_pick.__generator_ctor = _gen_ctor
        np_pick._casmi_compat = True
    import joblib

    np_pcg.PCG64 = _PCG64Compat
    try:
        return joblib.load(path)
    finally:
        np_pcg.PCG64 = real


class RankerEnsemble:
    def __init__(self, models: List, priors: Sequence[float], seeds: Sequence[int]):
        self.models = models
        self.priors = list(priors)
        self.seeds = list(seeds)

    @property
    def is_ready(self) -> bool:
        return bool(self.models)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        if not self.models:
            # ranker disabled -> fall back to the strongest single feature (library/analog)
            return X[:, 0] if X.shape[1] else np.zeros(X.shape[0], np.float32)
        out = np.zeros(X.shape[0], dtype=np.float64)
        for model in self.models:
            out += model.predict_proba(X)[:, 1]
        return (out / len(self.models)).astype(np.float32)

    def save(self, path: str) -> None:
        import joblib

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump({"models": self.models, "priors": self.priors, "seeds": self.seeds,
                     "features": FEATURE_NAMES}, path)

    @classmethod
    def load(cls, path: str) -> "RankerEnsemble":
        blob = joblib_load(path)
        return cls(blob["models"], blob["priors"], blob["seeds"])


def train_ranker(X: np.ndarray, Y: np.ndarray, M: np.ndarray,
                 cfg: Optional[Config] = None) -> RankerEnsemble:
    """Fit HistGradientBoosting classifiers across priors x seeds.

    X : (rows, features), Y : 0/1 truth, M : 0/1 flag "this row came from a
    class-1-like simulation" (used for the prior re-weighting).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    cfg = cfg or Config()
    rcfg = cfg.ranker
    models = []
    for prior in rcfg.priors:
        weights = np.where(M == 0, prior, 1.0 - prior).astype(np.float64)
        for seed in rcfg.seeds:
            model = HistGradientBoostingClassifier(random_state=seed, **rcfg.gbm)
            model.fit(X, Y, sample_weight=weights)
            models.append(model)
    return RankerEnsemble(models, rcfg.priors, rcfg.seeds)


def save_rows(X: np.ndarray, Y: np.ndarray, M: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, X=X.astype(np.float32), Y=Y.astype(np.int8), M=M.astype(np.int8))


def load_rows(path: str):
    z = np.load(path, allow_pickle=False)
    return z["X"], z["Y"], z["M"]
