"""Train the spectrum-to-fingerprint model with same-formula hard negatives.

Example (small local feasibility run):
    python scripts/08_train_fpnet_pairwise.py --config configs/default.yaml \
        --source-holdout enveda-np-examples --pairwise-weight 0.25 \
        --max-train-spectra 2000 --epochs 1 --d-model 64 --layers 1 --heads 4 \
        --batch-size 32 --max-peaks 64 --threads 4 \
        --output artifacts/pairwise-smoke/fpnet_pairwise.pt

The source holdout is identity-purged before training. The printed formula
panel MRR ranks each held-out truth only against structures with the same
molecular formula, isolating the isomer-ranking problem.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casmi.config import load_config
from casmi.fpnet import train_fpnet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train", default="train.parquet")
    parser.add_argument("--source-holdout", default="enveda-np-examples")
    parser.add_argument("--pairwise-weight", type=float, default=0.25)
    parser.add_argument("--pairwise-k", type=int, default=8)
    parser.add_argument("--pairwise-margin", type=float, default=0.5)
    parser.add_argument("--max-train-spectra", type=int, default=300_000)
    parser.add_argument("--max-val-spectra-per-key", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-peaks", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", default="artifacts/fpnet_pairwise.pt")
    args = parser.parse_args()

    cfg = load_config(args.config, {
        "paths.train": os.path.abspath(args.train),
        "paths.artifacts": os.path.abspath(os.path.dirname(args.output) or "."),
        "num_threads": args.threads,
        "fpnet.max_train_spectra": args.max_train_spectra,
        "fpnet.epochs": args.epochs,
        "fpnet.d_model": args.d_model,
        "fpnet.layers": args.layers,
        "fpnet.heads": args.heads,
        "fpnet.batch_size": args.batch_size,
        "fpnet.max_peaks": args.max_peaks,
    })
    structures = pd.read_parquet(
        os.path.join("artifacts", "structures.parquet"),
        columns=["inchikey14", "key", "normalized_smiles", "molecular_formula"],
    )
    train_fpnet(cfg, structures, source_holdout=args.source_holdout,
                pairwise_weight=args.pairwise_weight, pairwise_k=args.pairwise_k,
                pairwise_margin=args.pairwise_margin,
                max_val_spectra_per_key=args.max_val_spectra_per_key,
                out_path=os.path.abspath(args.output))


if __name__ == "__main__":
    main()
