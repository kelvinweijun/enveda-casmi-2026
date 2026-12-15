"""Retrain the FPNet hard-negative baseline on the refreshed CASMI data."""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
from rdkit import rdBase

from casmi.config import load_config
from casmi.fpnet import train_fpnet
from casmi.library import structure_table


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-path", default="/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    p.add_argument("--out-dir", default="/kaggle/working/matched-fpnet-results")
    p.add_argument("--source-holdout", default="enveda-np-examples")
    p.add_argument("--max-train-spectra", type=int, default=100000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-peaks", type=int, default=96)
    p.add_argument("--negative-pool", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"metric-pinned RDKit 2026.03.3 required, found {rdBase.rdkitVersion}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    os.makedirs(a.out_dir, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed); torch.set_num_threads(a.threads)

    structures = structure_table(a.train_path,
                                 cache=os.path.join(a.out_dir, "structures.parquet"),
                                 workers=a.threads)
    cfg = load_config(None, {
        "paths.train": a.train_path, "paths.working": a.out_dir,
        "paths.artifacts": a.out_dir, "num_threads": a.threads, "seed": a.seed,
        "fpnet.max_train_spectra": a.max_train_spectra, "fpnet.epochs": a.epochs,
        "fpnet.d_model": a.d_model, "fpnet.layers": a.layers,
        "fpnet.heads": a.heads, "fpnet.batch_size": a.batch_size,
        "fpnet.max_peaks": a.max_peaks, "fpnet.lr": 1e-4,
    })
    checkpoint = os.path.join(a.out_dir, "matched_hard_fpnet.pt")
    train_fpnet(cfg, structures, out_path=checkpoint,
                source_holdout=a.source_holdout, pairwise_weight=0.25,
                pairwise_k=8, pairwise_margin=0.5,
                pairwise_hard_pool=a.negative_pool,
                pairwise_hard_fraction=0.75,
                pairwise_loss="hinge", max_val_spectra_per_key=4)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    report = blob.get("formula_report") or {}
    report.update({"architecture": "spectrum-transformer -> Morgan fingerprints",
                   "train_spectra": blob.get("train_spectra", a.max_train_spectra),
                   "epochs": a.epochs, "negative_pool": a.negative_pool,
                   "source_holdout": a.source_holdout})
    out = os.path.join(a.out_dir, "matched_hard_fpnet_source_validation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print("[result] " + json.dumps({k: v for k, v in report.items() if k != "ranks_by_key"}, sort_keys=True), flush=True)
    print(f"[result] saved {out}", flush=True)


if __name__ == "__main__":
    main()
