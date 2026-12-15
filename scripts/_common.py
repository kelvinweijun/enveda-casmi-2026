"""Shared helpers for the numbered pipeline scripts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi import CandidatePool, Config, Pipeline, RankerEnsemble, SpectralLibrary, load_config  # noqa: E402
from casmi.prior import load_popularity  # noqa: E402


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="dotted override, e.g. --set library.ingest_libs=null")
    return parser


def build_config(args: argparse.Namespace) -> Config:
    overrides: Dict[str, object] = {}
    for item in args.set:
        key, _, raw = item.partition("=")
        overrides[key] = _coerce(raw)
    cfg = load_config(args.config, overrides)
    os.makedirs(cfg.paths.artifacts, exist_ok=True)
    return cfg


def _coerce(raw: str):
    lowered = raw.strip().lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return json.loads(raw)
    except Exception:
        if "," in raw:
            return [part.strip() for part in raw.split(",") if part.strip()]
        return raw


# ---------------------------------------------------------------------------
# cache metadata: a rebuilt exclusion set or config change must invalidate the
# stored index, otherwise a stage silently loads a leaky library.
# ---------------------------------------------------------------------------

def _file_stamp(path: str):
    try:
        st = os.stat(path)
        return [int(st.st_size), int(st.st_mtime)]
    except OSError:
        return None


def _cache_valid(path: str, meta: dict) -> bool:
    # Submit kernel only: the caches ship as a dataset built from this exact
    # config (byte-identical across platforms), but mtime stamps can never
    # match a fresh mount - trust file presence when explicitly told to.
    if os.environ.get("CASMI_TRUST_CACHE") == "1" and os.path.exists(path):
        return True
    meta_path = path + ".meta.json"
    if not (os.path.exists(path) and os.path.exists(meta_path)):
        return False
    try:
        with open(meta_path, encoding="utf-8") as fh:
            stored = json.load(fh)
    except (OSError, ValueError):
        return False
    return stored == meta


def _cache_write_meta(path: str, meta: dict) -> None:
    with open(path + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)


def library_meta(cfg: Config, exclude=None) -> dict:
    lc = cfg.library
    exclude = sorted(int(x) for x in (exclude or ()))
    return {
        "kind": "library",
        "ingest_libs": lc.ingest_libs,
        "max_spectra": lc.max_spectra,
        "max_per_structure": lc.max_per_structure,
        "int_floor": lc.int_floor,
        "max_peaks": lc.max_peaks,
        "int_power": lc.int_power,
        "entropy_weight": lc.entropy_weight,
        "mz_tol": lc.mz_tol,
        "seed": cfg.seed,
        "train": _file_stamp(cfg.paths.train),
        "structures": _file_stamp(os.path.join(cfg.paths.artifacts, "structures.parquet")),
        "n_exclude": len(exclude),
        "exclude_sha1": hashlib.sha1(",".join(map(str, exclude)).encode()).hexdigest(),
    }


def pool_meta(cfg: Config) -> dict:
    pc = cfg.pool
    return {
        "kind": "pool",
        "fp_bits": pc.fp_bits,
        "use_maccs": pc.use_maccs,
        "external_smiles_files": pc.external_smiles_files,
        "train": _file_stamp(cfg.paths.train),
        "structures": _file_stamp(os.path.join(cfg.paths.artifacts, "structures.parquet")),
    }


def library_path(cfg: Config) -> str:
    return os.path.join(cfg.paths.artifacts, "library.npz")


def pool_path(cfg: Config) -> str:
    return os.path.join(cfg.paths.artifacts, "pool.npz")


def ranker_path(cfg: Config) -> str:
    return cfg.ranker.checkpoint or os.path.join(cfg.paths.artifacts, "ranker.joblib")


def load_library(cfg: Config, build: bool = True) -> SpectralLibrary:
    path = library_path(cfg)
    meta = library_meta(cfg, exclude=None)
    if cfg.library.cache and _cache_valid(path, meta):
        print(f"[load] library cache {path}", flush=True)
        return SpectralLibrary.load(path, cfg)
    if not build:
        raise FileNotFoundError(path)
    lib = SpectralLibrary.build(cfg)
    if cfg.library.cache:
        lib.save(path)
        _cache_write_meta(path, meta)
        print(f"[save] {path}", flush=True)
    return lib


def load_pool(cfg: Config, build: bool = True) -> CandidatePool:
    path = pool_path(cfg)
    if _cache_valid(path, pool_meta(cfg)):
        print(f"[load] pool cache {path}", flush=True)
        return CandidatePool.load(path)
    if not build:
        raise FileNotFoundError(path)
    pool = CandidatePool.build(cfg)
    pool.save(path)
    _cache_write_meta(path, pool_meta(cfg))
    print(f"[save] {path}", flush=True)
    return pool


def load_ranker(cfg: Config) -> Optional[RankerEnsemble]:
    path = ranker_path(cfg)
    if cfg.ranker.enabled and os.path.exists(path):
        print(f"[load] ranker {path}", flush=True)
        return RankerEnsemble.load(path)
    return None


def load_fpnet(cfg: Config):
    from casmi.fpnet import FPNetRunner

    if not cfg.fpnet.enabled:
        return None
    runner = FPNetRunner(cfg)
    if runner.available:
        print(f"[load] FPNet checkpoints ready (nbits={runner.nbits})", flush=True)
        return runner
    print("[fpnet] no checkpoint found - the fingerprint channel stays off", flush=True)
    return None


def load_pubchem(cfg: Config, pool=None):
    if not cfg.pubchem.enabled:
        return None
    from casmi.pubchem import PubChemChannel

    pc_dir = cfg.pubchem.pc_dir
    pop_dir = cfg.pubchem.pop_dir
    if not pc_dir or not os.path.exists(os.path.join(pc_dir, "pc_mass.npy")):
        print(f"[pubchem] tier not found at {pc_dir!r} - channel stays off", flush=True)
        return None
    if pop_dir and not os.path.exists(os.path.join(pop_dir, "pc_lsid.npy")):
        print(f"[pubchem] pop arrays not found at {pop_dir!r} - running without pop", flush=True)
        pop_dir = ""
    keys = list(pool.keys) if pool is not None else []
    channel = PubChemChannel(pc_dir, pop_dir, keys, nbits=cfg.fpnet.nbits,
                             workers=cfg.pubchem.workers, ppm=10.0,
                             pop_lam=cfg.pubchem.pop_lam, k=cfg.inference.topn,
                             max_window=cfg.pubchem.max_window,
                             cache_dir=cfg.paths.artifacts)
    print(f"[load] PubChem channel tier={pc_dir} pop={'on' if pop_dir else 'off'} "
          f"workers={channel.workers}", flush=True)
    return channel


def build_pipeline(cfg: Config, library: Optional[SpectralLibrary] = None,
                   pool: Optional[CandidatePool] = None) -> Pipeline:
    library = library if library is not None else load_library(cfg)
    pool = pool if pool is not None else load_pool(cfg)
    return Pipeline(cfg, library, pool, fpnet=load_fpnet(cfg), ranker=load_ranker(cfg),
                    popularity=load_popularity(cfg), pubchem=load_pubchem(cfg, pool))


def validation_inputs(cfg: Config):
    """Evaluation hold-out artefacts written by 03_make_validation.py."""
    art = cfg.paths.artifacts
    import pandas as pd

    test_df = pd.read_parquet(os.path.join(art, "pseudo_test.parquet"))
    with open(os.path.join(art, "labels.json"), encoding="utf-8") as fh:
        labels = json.load(fh)
    with open(os.path.join(art, "holdout_keys.json"), encoding="utf-8") as fh:
        keys = json.load(fh)
    exclude_path = os.path.join(art, "exclude_positions.json")
    exclude = set()
    if os.path.exists(exclude_path):
        with open(exclude_path, encoding="utf-8") as fh:
            exclude = set(json.load(fh))
    return test_df, labels, keys, exclude


def simulation_inputs(cfg: Config):
    """Ranker-simulation hold-out artefacts (disjoint from the evaluation set)."""
    art = cfg.paths.artifacts
    import pandas as pd

    test_df = pd.read_parquet(os.path.join(art, "pseudo_sim.parquet"))
    with open(os.path.join(art, "sim_labels.json"), encoding="utf-8") as fh:
        labels = json.load(fh)
    with open(os.path.join(art, "sim_holdout_keys.json"), encoding="utf-8") as fh:
        keys = json.load(fh)
    with open(os.path.join(art, "exclude_positions.json"), encoding="utf-8") as fh:
        exclude = set(json.load(fh))
    return test_df, labels, keys, exclude


def load_validation_library(cfg: Config, keys, exclude) -> SpectralLibrary:
    """Library for the pseudo test: both hold-out sets removed, then the
    caller's keys purged (class2).  The cache is keyed on the exclusion set so
    a stale, leaky index can never be reloaded."""
    if exclude:
        path = os.path.join(cfg.paths.artifacts, "library_val.npz")
        meta = library_meta(cfg, exclude=exclude)
        if _cache_valid(path, meta):
            print(f"[load] validation library cache {path}", flush=True)
            lib = SpectralLibrary.load(path, cfg)
        else:
            from casmi.library import structure_table

            structures = structure_table(cfg.paths.train,
                                         cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                         workers=cfg.num_threads)
            lib = SpectralLibrary.build(cfg, structures=structures, exclude_positions=set(exclude))
            lib.save(path)
            _cache_write_meta(path, meta)
            print(f"[save] {path}", flush=True)
    else:
        lib = load_library(cfg)
    if cfg.validation.mode == "class2":
        lib = lib.purge(keys)
        print(f"[validation] purged every spectrum of {len(keys)} hold-out keys", flush=True)
    return lib
