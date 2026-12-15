"""Configuration for the CASMI 2026 meta pipeline.

Every knob of the pipeline lives here so an experiment is one YAML edit. The
defaults implement commonly shared public approaches: spectral entropy library
search -> analog propagation -> MetFrag-lite -> spectrum-to-fingerprint network
-> GBDT ranker -> optional popularity prior -> fusion. They are a starting
point for validation, not a claim about the current leaderboard's best recipe.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Paths:
    comp_dir: str = ""               # empty -> auto-detect (Kaggle mount, else cwd)
    train: str = ""
    test: str = ""
    sample_submission: str = ""
    working: str = ""
    artifacts: str = "artifacts"
    external_dirs: List[str] = field(default_factory=list)

    def resolve(self) -> "Paths":
        slug = "enveda-CASMI26-molecule-id-mass-spectra"
        candidates = [
            f"/kaggle/input/competitions/{slug}",
            f"/kaggle/input/{slug}",
        ]
        if not self.comp_dir:
            self.comp_dir = next((c for c in candidates if os.path.isdir(c)), os.getcwd())
        if not self.working:
            self.working = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
        if not self.train:
            self.train = os.path.join(self.comp_dir, "train.parquet")
        if not self.test:
            self.test = os.path.join(self.comp_dir, "test.parquet")
        if not self.sample_submission:
            self.sample_submission = os.path.join(self.comp_dir, "sample_submission.csv")
        if not os.path.isabs(self.artifacts):
            self.artifacts = os.path.join(self.working, self.artifacts)
        return self


@dataclass
class LibraryCfg:
    # None = every ingest_lib.  The public notebooks search all of them; a subset
    # makes local runs fast (enveda-180 alone is 1.15M spectra of synthetic
    # screening compounds, i.e. the right instrument and the wrong chemistry).
    ingest_libs: Optional[List[str]] = None
    max_spectra: Optional[int] = None
    # Cap spectra kept per structure (seeded random pick).  The full index holds
    # 401M peaks (3.2 GB of float32 pairs -> ~6 GB while building); a cap of 5
    # keeps ~1.4M spectra and fits comfortably in 8 GB of RAM with almost no
    # recall loss (the median structure has 6 spectra).  null = keep everything.
    max_per_structure: Optional[int] = None
    ppm_window: float = 8.5          # timsTOF windows: 99% of masses land inside ~5 ppm
    ppm_fallback: float = 30.0
    int_floor: float = 0.002         # drop peaks below 0.2% of the base peak
    max_peaks: int = 256             # keep the N most intense peaks
    int_power: float = 1.0           # linear intensity, entropy weighting on top
    entropy_weight: bool = True
    mz_tol: float = 0.01             # Da tolerance for peak alignment
    cache: bool = True


@dataclass
class PoolCfg:
    # Candidate pool = training structures (+ optional external structure files).
    # The meta pool is ~710k structures (train 275k + COCONUT 2.0 462k).
    external_smiles_files: List[str] = field(default_factory=list)
    fp_bits: int = 2048              # Morgan radius 2
    use_maccs: bool = True
    ppm_window: float = 8.5
    ppm_fallback: float = 30.0
    max_candidates: int = 4000       # safety cap inside the fallback window


@dataclass
class AnalogCfg:
    enabled: bool = True
    window_da: float = 200.0         # +/- Da mass-shift search
    n_analog: int = 100              # analogs kept per molecule
    sim_power: float = 4.0           # sim^4 * Tanimoto weighting (0.498 -> 0.525 class-2 MRR)


@dataclass
class FragCfg:
    enabled: bool = True
    max_breaks: int = 2
    max_bonds: int = 34
    h_shifts: Tuple[int, ...] = (-2, -1, 0, 1, 2)
    workers: int = 4
    # Shortlist depth: explainability only separates same-formula isomers, so
    # the top-N candidates by retrieval evidence get explained, not all 4000.
    max_candidates: int = 300


@dataclass
class FpNetCfg:
    enabled: bool = True
    checkpoint: str = ""             # .pt file(s); empty -> train from scratch in the notebook
    nbits: int = 2048
    d_model: int = 512
    layers: int = 6
    heads: int = 8
    dropout: float = 0.1
    max_peaks: int = 128
    batch_size: int = 128
    lr: float = 1e-4
    epochs: int = 3
    max_train_spectra: int = 300_000
    val_fraction: float = 0.02       # identity-disjoint


@dataclass
class DeNovoCfg:
    enabled: bool = False            # generation is the only route to class 3 but has not
    max_peaks: int = 128             # paid off on the LB yet (see discussions)
    vocab_size: int = 512
    d_model: int = 512
    layers: int = 4
    heads: int = 8
    lr: float = 5e-5
    epochs: int = 1
    max_train_spectra: int = 200_000
    n_samples: int = 25
    temperature: float = 1.0
    max_new_tokens: int = 60


@dataclass
class RankerCfg:
    enabled: bool = True
    priors: Tuple[float, ...] = (0.30, 0.60)   # class-1 / class-2 hedging
    seeds: Tuple[int, ...] = (0, 1, 2, 3)
    gbm: Dict[str, Any] = field(default_factory=lambda: dict(
        max_depth=6, max_iter=500, learning_rate=0.03,
        min_samples_leaf=80, l2_regularization=1.0,
    ))
    rows_per_molecule: int = 60      # candidates sampled per simulated molecule
    checkpoint: str = ""


@dataclass
class PriorCfg:
    # Popularity prior: mu * (log1p(substances) + log1p(pubmed)) on the ranker score.
    # Works on natural products, hurts on synthetic ones -> keep it small.
    enabled: bool = False
    mu: float = 0.15
    file: str = ""                   # parquet/csv with inchikey14, substances, pubmed


@dataclass
class FusionCfg:
    # Rank-level fusion of the retrieval engines (reciprocal rank fusion).
    alpha_library: float = 1.0       # weight on the direct library list
    alpha_analog: float = 0.8        # weight on the analog-propagation list
    alpha_fpnet: float = 0.9         # weight on the spectrum->fingerprint list
    alpha_frag: float = 0.4
    lib_gate: float = 0.99           # lib_max >= gate -> promote the library argmax to rank 1
    topn: int = 60                   # depth handed to the ranker


@dataclass
class InferenceCfg:
    topn: int = 25                   # guesses written to the submission
    fallback_smiles: str = "CCO"
    smoke_n: Optional[int] = None    # process only N molecules (commit runs)
    per_spectrum: str = "max"        # aggregation of channel scores across a molecule's spectra


@dataclass
class ValidationCfg:
    n_holdout: int = 100
    n_sim_holdout: int = 200    # molecules simulated into ranker rows (disjoint from n_holdout)
    seed: int = 0               # evaluation hold-out seed
    sim_seed: int = 1           # ranker-simulation hold-out seed
    mode: str = "class2"             # 'class1' (keep other libs) | 'class2' (purge every spectrum)
    pool_purge: bool = False         # also drop hold-out keys from the candidate pool
    holdout_lib: str = "enveda-np-examples"
    max_spectra_per_molecule: int = 16
    fpnet_fold: bool = False         # purge holdout structures from FPNet training too


@dataclass
class PubChemCfg:
    # PubChem-only channel: ~105M structures searched outside the pool, fused
    # through the library gate + slot interleave (+ confident promotion).
    enabled: bool = False
    pc_dir: str = "tools/_tier"       # dir with pc_mass/pc_off/pc_smiles .npy
    pop_dir: str = "tools/_tier"      # dir with pc_lsid/pc_lpmid .npy ("" disables)
    pop_lam: float = 0.25
    lib_tau: float = 0.9              # lib_max >= tau -> PubChem stays out
    rel_th: float = 600.0             # fz_top - best_pool_fz above this -> aggressive slots
    s_tau: float = 6.0                # z-scored top S above this (+ pop) -> promote
    pop_tau: float = 5.0
    promote_rel: float = 250.0        # rel alone above this -> promote
    max_window: int = 6000            # safety cap on the mass-window size
    workers: int = 2


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    library: LibraryCfg = field(default_factory=LibraryCfg)
    pool: PoolCfg = field(default_factory=PoolCfg)
    analog: AnalogCfg = field(default_factory=AnalogCfg)
    frag: FragCfg = field(default_factory=FragCfg)
    fpnet: FpNetCfg = field(default_factory=FpNetCfg)
    denovo: DeNovoCfg = field(default_factory=DeNovoCfg)
    ranker: RankerCfg = field(default_factory=RankerCfg)
    prior: PriorCfg = field(default_factory=PriorCfg)
    pubchem: PubChemCfg = field(default_factory=PubChemCfg)
    fusion: FusionCfg = field(default_factory=FusionCfg)
    inference: InferenceCfg = field(default_factory=InferenceCfg)
    validation: ValidationCfg = field(default_factory=ValidationCfg)
    seed: int = 0
    num_threads: int = 0              # 0 = auto (cpu_count - 2, capped at 12)

    def __post_init__(self) -> None:
        self.paths = self.paths.resolve()
        for name, value in list(vars(self).items()):
            if isinstance(value, dict) and name.endswith("_cfg"):
                raise TypeError(name)

    # -- io -----------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)

    def update(self, overrides: Dict[str, Any]) -> "Config":
        for dotted, value in overrides.items():
            node: Any = self
            *parents, leaf = dotted.split(".")
            for part in parents:
                if not hasattr(node, part):
                    raise KeyError(f"unknown config key: {dotted}")
                node = getattr(node, part)
            if not hasattr(node, leaf):
                raise KeyError(f"unknown config key: {dotted}")
            setattr(node, leaf, value)
        return self


def resolve_workers(n: int) -> int:
    """Turn ``num_threads: 0`` into a sensible process count.

    Each worker imports RDKit (~200 MB), so we stop at 12 processes even on
    big machines - the metric-key pass is CPU bound and scales well up to that.
    """
    if n and n > 0:
        return n
    return int(max(2, min(12, (os.cpu_count() or 4) - 2)))


def _merge(target: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value
    return target


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Build a Config from defaults + optional YAML/JSON file + explicit overrides."""
    import yaml  # local import so the package works without PyYAML for plain defaults

    cfg = Config()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        merged = _merge(cfg.to_dict(), raw)
        cfg = _from_dict(merged)
    if overrides:
        cfg.update(overrides)
    return cfg.paths.resolve() and cfg


def _from_dict(data: Dict[str, Any]) -> Config:
    kwargs: Dict[str, Any] = {}
    known = {f.name: f for f in fields(Config)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"unknown config section: {key}")
        factory = known[key].default_factory
        if factory is not dataclasses.MISSING and callable(factory):
            default = factory()
        else:
            default = known[key].default
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            sub = {k: v for k, v in value.items() if hasattr(default, k)}
            kwargs[key] = dataclasses.replace(default, **sub)
        else:
            kwargs[key] = value
    return Config(**kwargs)
