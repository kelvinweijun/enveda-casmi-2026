"""Matched BCE, pairwise and molecule-grouped FPNet experiment.

Run on Kaggle with the competition data mounted and GPU enabled. The
enveda-np-examples spectra are the source-held-out panel; all matching
identities are removed from the training split before either model is fit.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from rdkit import rdBase

_here = os.path.dirname(os.path.abspath(__file__))
_package_root = _here if os.path.isdir(os.path.join(_here, "casmi")) else os.path.dirname(_here)
sys.path.insert(0, _package_root)

from casmi.config import load_config
from casmi.fpnet import train_fpnet
from casmi.library import structure_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--output-dir", default="/kaggle/working/pairwise-results")
    parser.add_argument("--source-holdout", default="enveda-np-examples")
    parser.add_argument("--max-train-spectra", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-peaks", type=int, default=96)
    parser.add_argument("--pairwise-weight", type=float, default=0.25)
    parser.add_argument("--pairwise-k", type=int, default=8)
    parser.add_argument("--pairwise-margin", type=float, default=0.5)
    parser.add_argument("--pairwise-hard-pool", type=int, default=0,
                        help="sample this many exact-formula decoys and mine the hardest; 0 keeps random negatives")
    parser.add_argument("--pairwise-hard-fraction", type=float, default=0.75,
                        help="fraction of pairwise negatives selected from the mined hard pool")
    parser.add_argument("--pairwise-temperature", type=float, default=1.0,
                        help="temperature for the hard-negative listwise softmax objective")
    parser.add_argument("--group-batch-size", type=int, default=16,
                        help="number of molecule identities per batch for group-level pairwise loss; 0 disables")
    parser.add_argument("--max-spectra-per-group", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"metric-pinned RDKit 2026.03.3 required, found {rdBase.rdkitVersion}")
    print(f"[environment] RDKit {rdBase.rdkitVersion}", flush=True)

    if args.train_path:
        train_path = os.path.abspath(args.train_path)
    else:
        options = [
            "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
            "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
            os.path.abspath("train.parquet"),
        ]
        train_path = next((p for p in options if os.path.exists(p)), "")
    if not train_path or not os.path.exists(train_path):
        raise FileNotFoundError("competition train.parquet is not mounted")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for the full matched experiment")

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    structures = structure_table(
        train_path,
        cache=os.path.join(out_dir, "structures.parquet"),
        workers=args.threads,
    )
    cfg = load_config(None, {
        "paths.train": train_path,
        "paths.working": out_dir,
        "paths.artifacts": out_dir,
        "num_threads": args.threads,
        "seed": args.seed,
        "fpnet.max_train_spectra": args.max_train_spectra,
        "fpnet.epochs": args.epochs,
        "fpnet.d_model": args.d_model,
        "fpnet.layers": args.layers,
        "fpnet.heads": args.heads,
        "fpnet.batch_size": args.batch_size,
        "fpnet.max_peaks": args.max_peaks,
        "fpnet.lr": 1e-4,
    })

    experiments = [
        ("bce", 0.0, 0, 0, "hinge"),
        ("same_formula_pairwise", args.pairwise_weight, 0, 0, "hinge"),
    ]
    if args.pairwise_hard_pool > 0:
        experiments.append(("same_formula_hard_mined", args.pairwise_weight,
                            args.pairwise_hard_pool, 0, "hinge"))
        experiments.append(("same_formula_hard_listwise", args.pairwise_weight,
                            args.pairwise_hard_pool, 0, "listwise"))
        if args.group_batch_size > 0:
            experiments.append(("same_formula_hard_mined_grouped", args.pairwise_weight,
                                args.pairwise_hard_pool, args.group_batch_size, "hinge"))

    results = {}
    for name, weight, hard_pool, group_batch_size, loss_type in experiments:
        # Identical initialisation and row sampling make the objective the only
        # intended difference between the two models.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        path = os.path.join(out_dir, f"fpnet_{name}.pt")
        print(f"\n[experiment] {name} pairwise_weight={weight}", flush=True)
        train_fpnet(
            cfg, structures, out_path=path, source_holdout=args.source_holdout,
            pairwise_weight=weight, pairwise_k=args.pairwise_k,
            pairwise_margin=args.pairwise_margin,
            pairwise_hard_pool=hard_pool,
            pairwise_hard_fraction=args.pairwise_hard_fraction,
            pairwise_loss=loss_type,
            pairwise_temperature=args.pairwise_temperature,
            group_batch_size=group_batch_size,
            max_spectra_per_group=args.max_spectra_per_group,
            max_val_spectra_per_key=4,
        )
        blob = torch.load(path, map_location="cpu", weights_only=False)
        results[name] = {
            "pairwise_weight": weight,
            "pairwise_hard_pool": hard_pool,
            "pairwise_hard_fraction": args.pairwise_hard_fraction if hard_pool > 0 else 0.0,
            "pairwise_loss": loss_type,
            "pairwise_temperature": args.pairwise_temperature if loss_type == "listwise" else 0.0,
            "group_batch_size": group_batch_size,
            "max_spectra_per_group": args.max_spectra_per_group if group_batch_size > 0 else 0,
            "val_bitwise_hit": blob.get("val_hit"),
            "formula_report": blob.get("formula_report"),
            "checkpoint": os.path.basename(path),
        }

    base = results["bce"]["formula_report"]
    if base and base.get("molecules"):
        for name in ("same_formula_pairwise", "same_formula_hard_mined"):
            if name not in results:
                continue
            report = results[name]["formula_report"]
            if report and report.get("molecules"):
                results[name]["delta_formula_mrr_vs_bce"] = report["formula_mrr"] - base["formula_mrr"]
                results[name]["delta_top1_vs_bce"] = report["top1"] - base["top1"]
        if "same_formula_hard_mined" in results:
            hard = results["same_formula_hard_mined"]["formula_report"]
            random_pair = results["same_formula_pairwise"]["formula_report"]
            if hard and random_pair and hard.get("molecules") and random_pair.get("molecules"):
                results["hard_mining_delta_formula_mrr_vs_random_pairwise"] = (
                    hard["formula_mrr"] - random_pair["formula_mrr"])
                results["hard_mining_delta_top1_vs_random_pairwise"] = hard["top1"] - random_pair["top1"]
        if ("same_formula_hard_mined" in results and
                "same_formula_hard_listwise" in results):
            hinge = results["same_formula_hard_mined"]["formula_report"].get("ranks_by_key", {})
            listwise = results["same_formula_hard_listwise"]["formula_report"].get("ranks_by_key", {})
            common = sorted(set(hinge) & set(listwise))
            if common:
                delta = (np.asarray([1.0 / listwise[k] for k in common], np.float64) -
                         np.asarray([1.0 / hinge[k] for k in common], np.float64))
                rng = np.random.default_rng(args.seed)
                boot = np.empty(args.bootstrap_replicates, np.float64)
                for start in range(0, args.bootstrap_replicates, 512):
                    n = min(512, args.bootstrap_replicates - start)
                    ix = rng.integers(0, len(delta), size=(n, len(delta)))
                    boot[start:start + n] = delta[ix].mean(axis=1)
                hinge_top1 = np.asarray([hinge[k] == 1 for k in common])
                listwise_top1 = np.asarray([listwise[k] == 1 for k in common])
                results["listwise_delta_vs_hard_mining"] = {
                    "n": len(common), "delta_formula_mrr": float(delta.mean()),
                    "bootstrap_95ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                    "top1_delta": float(listwise_top1.mean() - hinge_top1.mean()),
                    "wins": int(np.sum(delta > 0)), "losses": int(np.sum(delta < 0)),
                    "ties": int(np.sum(delta == 0)),
                }
        if ("same_formula_hard_mined" in results and
                "same_formula_hard_mined_grouped" in results):
            rowwise = results["same_formula_hard_mined"]["formula_report"].get("ranks_by_key", {})
            grouped = results["same_formula_hard_mined_grouped"]["formula_report"].get("ranks_by_key", {})
            common = sorted(set(rowwise) & set(grouped))
            if common:
                delta = (np.asarray([1.0 / grouped[k] for k in common], np.float64) -
                         np.asarray([1.0 / rowwise[k] for k in common], np.float64))
                rng = np.random.default_rng(args.seed)
                boot = np.empty(args.bootstrap_replicates, np.float64)
                for start in range(0, args.bootstrap_replicates, 512):
                    n = min(512, args.bootstrap_replicates - start)
                    ix = rng.integers(0, len(delta), size=(n, len(delta)))
                    boot[start:start + n] = delta[ix].mean(axis=1)
                row_top1 = np.asarray([rowwise[k] == 1 for k in common])
                group_top1 = np.asarray([grouped[k] == 1 for k in common])
                results["grouped_delta_vs_rowwise_hard_mining"] = {
                    "n": len(common), "delta_formula_mrr": float(delta.mean()),
                    "bootstrap_95ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                    "top1_delta": float(group_top1.mean() - row_top1.mean()),
                    "wins": int(np.sum(delta > 0)), "losses": int(np.sum(delta < 0)),
                    "ties": int(np.sum(delta == 0)),
                }
    report_path = os.path.join(out_dir, "pairwise_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print("\n[comparison] " + json.dumps(results, sort_keys=True), flush=True)
    print(f"[comparison] saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
