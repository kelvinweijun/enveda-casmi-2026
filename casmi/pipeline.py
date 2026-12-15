"""End-to-end inference: one ranked list of up to 25 SMILES per molecule.

Order of operations for every test molecule (this is the shape every notebook
currently on the leaderboard shares):

1. neutral mass from the precursor m/z and adduct (median over the molecule's
   spectra - a molecule is measured several times at several collision energies
   and as several adducts, and *all* of that evidence has to collapse into one
   list),
2. direct library search in a tight mass window        -> class-1 evidence,
3. mass-shifted analog propagation in a wide window     -> class-2 evidence,
4. exact-mass candidate window over the structure pool,
5. MetFrag-lite explainability of those candidates      -> isomer evidence,
6. spectrum->fingerprint log-odds  f . z                -> structure evidence,
7. feature matrix -> GBDT ensemble (+ optional popularity prior),
8. de-duplicate on the metric key, keep 25.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .candidates import CandidatePool
from .config import Config
from .features import build_features
from .library import SpectralLibrary
from .metric import validate_submission
from .ranker import RankerEnsemble
from .spectrum import merge_spectra, peaks_for_model


class Pipeline:
    def __init__(self, cfg: Config, library: SpectralLibrary, pool: CandidatePool,
                 fpnet=None, ranker: Optional[RankerEnsemble] = None,
                 popularity: Optional[Dict[str, float]] = None,
                 pubchem=None):
        self.cfg = cfg
        self.library = library
        self.pool = pool
        self.fpnet = fpnet
        self.ranker = ranker or RankerEnsemble([], [], [])
        self.popularity = popularity or {}
        self.pubchem = pubchem
        self._key_to_lib_code = library.key_to_code

    # ------------------------------------------------------------------ helpers
    def _pop_array(self, keys: Sequence[str]) -> Optional[np.ndarray]:
        if not self.cfg.prior.enabled or not self.popularity:
            return None
        return np.array([self.popularity.get(k, 0.0) for k in keys], dtype=np.float32)

    def _fp_logits(self, rows: List[dict]) -> Optional[np.ndarray]:
        if self.fpnet is None or not getattr(self.fpnet, "available", False):
            return None
        return self.fpnet.logits(rows)

    def _record(self, group: pd.DataFrame) -> List[dict]:
        return [r._asdict() for r in group.itertuples()]

    @staticmethod
    def _frag_shortlist(n: int, lib_scores, analog_pairs, logits, bits, cfg) -> np.ndarray:
        """Candidates MetFrag-lite gets to explain.

        Fragmenting every candidate in a 4000-deep window costs minutes per
        molecule; the discussion threads say explainability only separates
        same-formula isomers, so a few hundred candidates ranked by the other
        channels keep the value and drop the cost.
        """
        limit = int(cfg.frag.max_candidates or 0)
        if limit <= 0 or n <= limit:
            return np.arange(n, dtype=np.int64)
        prelim = np.zeros(n, dtype=np.float64)

        def add(values) -> None:
            v = np.asarray(values, dtype=np.float64)
            if v.size != n or not np.isfinite(v).any() or np.nanmax(v) <= 0:
                return
            order = np.argsort(-v, kind="mergesort")
            ranks = np.empty(n, dtype=np.float64)
            ranks[order] = np.arange(n)
            prelim[:] += ranks

        add(lib_scores)
        if analog_pairs:
            a = np.zeros(n, dtype=np.float64)
            for pos, sim in analog_pairs:
                a[int(pos)] = sim
            add(a)
        if logits is not None:
            width = bits.shape[1]
            z = np.asarray(logits, dtype=np.float32)
            if z.size < width:
                z = np.concatenate([z, np.zeros(width - z.size, np.float32)])
            else:
                z = z[:width]
            add(bits.astype(np.float32) @ z)
        return np.argsort(prelim, kind="mergesort")[:limit].astype(np.int64)

    # ------------------------------------------------------------------ scoring
    def score_molecule(self, group: pd.DataFrame) -> dict:
        cfg = self.cfg
        t0 = time.time()
        spectra = [(np.asarray(m, np.float64), np.asarray(i, np.float64))
                   for m, i in zip(group.ms2_mzs.values, group.ms2_normalized_intensities.values)]
        from .chemistry import neutral_mass

        nm = neutral_mass(group.precursor_mz.to_numpy(np.float64), group.adduct.values)
        target = self.library.molecule_target(nm)
        out = {"target": target, "cand": np.zeros(0, np.int64), "feats": np.zeros((0, 0), np.float32),
               "probs": np.zeros(0, np.float32), "smiles": [], "diag": {}}
        if not np.isfinite(target):
            return out

        fused = merge_spectra(spectra, mz_tol=cfg.library.mz_tol)
        all_spectra = list(spectra)
        if fused[0].size:
            all_spectra.append(fused)

        # channel 1 - direct library ------------------------------------------------
        lib_hits = self.library.search_direct(all_spectra, target)

        # channel 2 - analog propagation -------------------------------------------
        analogs: List[Tuple[int, float]] = []
        if cfg.analog.enabled:
            analogs = self.library.search_analog(all_spectra, target, cfg.analog.window_da,
                                                 cfg.analog.n_analog, cfg.analog.sim_power)

        # candidate window ----------------------------------------------------------
        cand = self.pool.window(target, cfg.pool.ppm_window, cap=cfg.pool.max_candidates)
        if cand.size == 0:
            cand = self.pool.window(target, cfg.pool.ppm_fallback, cap=cfg.pool.max_candidates)
        if cand.size == 0:
            return out
        bits = self.pool.fps(cand)

        lib_scores = np.zeros(cand.size, dtype=np.float32)
        for i, code in enumerate(cand):
            key = self.pool.keys[code]
            lib_code = self._key_to_lib_code.get(key)
            if lib_code is not None:
                lib_scores[i] = lib_hits.scores.get(lib_code, 0.0)

        # analogs -> positions inside ``cand`` (pool index != window position)
        pos_of_pool = {int(c): i for i, c in enumerate(cand)}
        analog_pairs: List[Tuple[int, float]] = []
        for key_code, sim in analogs:
            key = self.library.structures.key.values[key_code]
            idx = self.pool.k2i.get(key)
            if idx is None:
                continue
            pos = pos_of_pool.get(int(idx))
            if pos is not None:
                analog_pairs.append((pos, float(sim)))
        analog_lookup = dict(analog_pairs)

        # channel 4 - fingerprint logits (computed first: it selects the frag shortlist)
        logits = self._fp_logits(self._record(group))

        # channel 3 - MetFrag-lite, on the shortlist the other channels prefer ------------
        frag = np.zeros(cand.size, dtype=np.float32)
        if cfg.frag.enabled:
            from .frag import frag_scores

            shortlist = self._frag_shortlist(cand.size, lib_scores, analog_pairs, logits, bits, cfg)
            cand_smiles = [self.pool.smiles[int(c)] for c in cand[shortlist]]
            ion_mode = float(np.mean([1.0 if m == "positive" else -1.0
                                      for m in group.ionization_mode.fillna("positive")]))
            peaks = []
            for mz, inten in all_spectra:
                from .spectrum import clean

                m2, i2 = clean(np.asarray(mz, np.float32), np.asarray(inten, np.float32),
                               floor=cfg.library.int_floor, topk=cfg.library.max_peaks,
                               power=1.0, ent_weight=False)
                peaks.append((m2.astype(np.float64), i2.astype(np.float64)))
            frag[shortlist] = frag_scores(cand_smiles, all_spectra, ion_mode, cfg, peaks=peaks)

        # popularity ------------------------------------------------------------------
        cand_keys = [self.pool.keys[c] for c in cand]
        pop = self._pop_array(cand_keys)

        # features + rank ---------------------------------------------------------------
        feats = build_features(bits, lib_scores, analog_pairs, frag, logits,
                               popularity=pop, sim_power=cfg.analog.sim_power)
        if self.ranker.is_ready:
            probs = self.ranker.predict(feats)
        else:
            probs = self._fallback_scores(lib_scores, analog_lookup, bits, logits, frag)

        if cfg.prior.enabled and pop is not None and probs.size:
            probs = probs + cfg.prior.mu * pop

        order = np.argsort(-probs, kind="mergesort")

        # class-1 gate: the ranker was trained on purged libraries, so it has
        # never seen a positive row with a direct library hit and actively
        # demotes them.  When the direct search is near-certain (lib_max >=
        # lib_gate) the library argmax wins rank 1 outright; the val set keeps
        # lib_max ~ 0 (purged), so this never fires there.
        lib_max = float(lib_scores.max()) if lib_scores.size else 0.0
        if lib_max >= cfg.fusion.lib_gate:
            im = int(np.argmax(lib_scores))
            order = np.concatenate(([im], order[order != im]))

        out.update({
            "cand": cand, "feats": feats, "probs": probs, "order": order,
            "lib_max": float(lib_scores.max()) if lib_scores.size else 0.0,
            "n_candidates": int(cand.size),
            "diag": {"target": target, "n_candidates": int(cand.size),
                     "lib_max": float(lib_scores.max()) if lib_scores.size else 0.0,
                     "analog_best": float(analog_pairs[0][1]) if analog_pairs else 0.0,
                     "has_logits": logits is not None, "seconds": time.time() - t0},
        })
        return out

    def _fallback_scores(self, lib_scores, analog_lookup, bits, logits, frag) -> np.ndarray:
        """Reciprocal-rank fusion used before the ranker is trained (or if it is off)."""
        f = self.cfg.fusion
        n = lib_scores.size
        if n == 0:
            return np.zeros(0, np.float32)
        score = np.zeros(n, dtype=np.float64)

        def add_rank(values: np.ndarray, weight: float, k: float = 3.0) -> None:
            valid = np.isfinite(values) & (values > 0)
            if not valid.any():
                return
            order = np.argsort(-values, kind="mergesort")
            ranks = np.empty(n, dtype=np.float64)
            ranks[order] = np.arange(n)
            score[valid] += weight / (k + ranks[valid])

        add_rank(lib_scores, f.alpha_library)
        analog_values = np.zeros(n, dtype=np.float32)
        for i in range(n):
            analog_values[i] = analog_lookup.get(int(i), 0.0)
        add_rank(analog_values, f.alpha_analog)
        if logits is not None:
            width = bits.shape[1]
            z = np.asarray(logits, dtype=np.float32)
            if z.size < width:
                z = np.concatenate([z, np.zeros(width - z.size, np.float32)])
            else:
                z = z[:width]
            add_rank(bits.astype(np.float32) @ z, f.alpha_fpnet)
        add_rank(np.asarray(frag, np.float32), f.alpha_frag)
        return score.astype(np.float32)

    # ----------------------------------------------------------------- submission
    def ranked_list(self, scored: dict, topn: int) -> Tuple[List[str], List[str]]:
        """Top-``topn`` metric-deduped (smiles, keys) in ranker order."""
        if not len(scored.get("cand", [])):
            return [], []
        cand = scored["cand"]
        order = scored.get("order", np.arange(len(cand)))
        smis: List[str] = []
        keys: List[str] = []
        seen = set()
        for idx in order[: max(topn * 2, topn)]:
            key = self.pool.keys[cand[idx]]
            if key in seen:
                continue
            seen.add(key)
            smiles = self.pool.smiles[cand[idx]]
            if not smiles:
                continue
            smis.append(str(smiles))
            keys.append(key)
            if len(smis) >= topn:
                break
        return smis, keys

    def ranked_smiles(self, scored: dict, topn: int) -> List[str]:
        return self.ranked_list(scored, topn)[0]

    def _best_pool_fz(self, scored: dict, z) -> float:
        """max f.z over the pool window with the same z (the gate's baseline)."""
        if z is None:
            return float("nan")
        cand = scored.get("cand", np.zeros(0, np.int64))
        if not len(cand):
            target = scored.get("target")
            if target is None or not np.isfinite(target):
                return float("nan")
            cand = self.pool.window(target, self.cfg.pool.ppm_fallback,
                                    cap=self.cfg.pool.max_candidates)
        if not len(cand):
            return float("nan")
        bits = self.pool.fps(cand).astype(np.float32)
        width = bits.shape[1]
        z = np.asarray(z, np.float32)
        if z.size < width:
            z = np.concatenate([z, np.zeros(width - z.size, np.float32)])
        else:
            z = z[:width]
        return float((bits @ z).max())

    def predict_all(self, test_df: pd.DataFrame, k: Optional[int] = None,
                    verbose: bool = True) -> List[Tuple[str, List[str]]]:
        """Final per-molecule lists (main list, optionally gated+merged with PubChem)."""
        cfg = self.cfg
        k = k or cfg.inference.topn
        groups = list(test_df.groupby("molecule_id", sort=False))
        if cfg.inference.smoke_n:
            groups = groups[: cfg.inference.smoke_n]
        t0 = time.time()
        phase1 = []
        for i, (molecule_id, group) in enumerate(groups):
            scored = self.score_molecule(group)
            base = self.ranked_list(scored, k)
            phase1.append((molecule_id, group, scored, base))
            if verbose and (i % 25 == 0 or i == len(phase1) - 1):
                print(f"  [{i + 1}/{len(groups)}] {molecule_id} "
                      f"cand={scored['diag'].get('n_candidates')} "
                      f"lib={scored['diag'].get('lib_max', 0):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        pc_results: Dict[str, dict] = {}
        z_by_mid: Dict[str, np.ndarray] = {}
        if self.pubchem is not None and cfg.pubchem.enabled and self.fpnet is not None:
            from .pubchem import molecule_logits

            tasks = []
            for molecule_id, group, scored, _base in phase1:
                target = scored.get("target")
                if target is None or not np.isfinite(target):
                    continue
                z = molecule_logits(self.fpnet, group, cfg)
                if z is None:
                    continue
                z_by_mid[molecule_id] = z
                tasks.append((molecule_id, float(target), z))
            if tasks:
                tpc = time.time()
                pc_results = self.pubchem.probe_many(tasks)
                if verbose:
                    print(f"[pubchem] probed {len(pc_results)} molecules "
                          f"{time.time() - tpc:.0f}s", flush=True)
        finals: List[Tuple[str, List[str]]] = []
        stats: Dict[str, int] = {}
        for molecule_id, _group, scored, (base_smis, base_keys) in phase1:
            p = pc_results.get(molecule_id)
            if p is not None:
                p["best_pool_fz"] = self._best_pool_fz(scored, z_by_mid.get(molecule_id))
                from .pubchem import finalize_list

                final, info = finalize_list(base_smis, base_keys,
                                            float(scored.get("lib_max", 0.0) or 0.0),
                                            p, cfg.pubchem, n=k)
                stats[info["tag"]] = stats.get(info["tag"], 0) + 1
            else:
                final = list(base_smis)
            if not final:
                final = [cfg.inference.fallback_smiles]
            finals.append((molecule_id, final))
        if stats:
            print(f"[pubchem] merge stats {stats}", flush=True)
        return finals

    def run(self, test_df: pd.DataFrame, sample: Optional[pd.DataFrame] = None,
            verbose: bool = True) -> pd.DataFrame:
        cfg = self.cfg
        finals = self.predict_all(test_df, verbose=verbose)
        rows = [(molecule_id, ";".join(smiles)) for molecule_id, smiles in finals]
        submission = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
        return finish_submission(submission, sample, cfg.inference)


def finish_submission(submission: pd.DataFrame, sample: Optional[pd.DataFrame],
                      inference_cfg) -> pd.DataFrame:
    """Align to the sample, pad to 25 guesses, and assert the format rules."""
    if sample is not None:
        submission = sample[["molecule_id"]].merge(submission, on="molecule_id", how="left")
        submission["smiles"] = submission["smiles"].fillna(inference_cfg.fallback_smiles)

    def pad(cell: str) -> str:
        tokens = [t for t in str(cell).split(";") if t.strip()]
        if len(tokens) < inference_cfg.topn:
            tokens += [inference_cfg.fallback_smiles] * (inference_cfg.topn - len(tokens))
        return ";".join(tokens[: inference_cfg.topn])

    submission["smiles"] = submission["smiles"].map(pad)
    if sample is not None:
        problems = validate_submission(submission, sample)
        if problems:
            raise ValueError("invalid submission: " + "; ".join(problems))
    return submission
