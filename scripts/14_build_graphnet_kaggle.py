"""Build a self-contained Kaggle GPU notebook for graph-contrastive validation."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kaggle_spectrum_graph")
    ap.add_argument("--kernel-id", default="training-owner-a/casmi26-spectrum-graph-contrastive")
    ap.add_argument("--title", default="CASMI26 Spectrum Graph Contrastive")
    ap.add_argument("--max-train-spectra", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--graph-layers", type=int, default=3)
    ap.add_argument("--negative-pool", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--fp-aux-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--grouped-training", action="store_true")
    ap.add_argument("--group-batch-size", type=int, default=64)
    ap.add_argument("--max-group-spectra", type=int, default=4)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package = os.path.join(root, "casmi")
    trainer = os.path.join(root, "scripts", "13_graphnet_source_validation.py")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # Keep the package self-contained: library.py imports similarity.py,
        # and the package's imports may grow as shared utilities evolve.
        for name in sorted(os.listdir(package)):
            if name.endswith(".py"):
                zf.write(os.path.join(package, name), arcname=f"casmi/{name}")
        zf.write(trainer, arcname="train_graphnet_validation.py")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    source = [
        "from pathlib import Path\n",
        "import base64, importlib.metadata, io, os, subprocess, sys, zipfile\n",
        "try:\n",
        "    rdkit_version = importlib.metadata.version('rdkit')\n",
        "except importlib.metadata.PackageNotFoundError:\n",
        "    rdkit_version = ''\n",
        "if rdkit_version.replace('.03.', '.3.') != '2026.3.3':\n",
        "    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'\n",
        "    wheels = sorted(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{tag}-*.whl'))\n",
        "    assert wheels, f'Attach the RDKit 2026.03.3 offline wheel for {tag}.'\n",
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(wheels[0])])\n",
        "from rdkit import rdBase\n",
        "assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion\n",
        "print('Official-metric RDKit:', rdBase.rdkitVersion)\n",
        "import torch\n",
        "assert torch.cuda.is_available(), 'Enable GPU accelerator'\n",
        "print('GPU:', torch.cuda.get_device_name(0))\n",
        f"bundle = base64.b64decode({encoded!r})\n",
        "source_dir = Path('/kaggle/working/graphnet_src'); source_dir.mkdir(parents=True, exist_ok=True)\n",
        "with zipfile.ZipFile(io.BytesIO(bundle)) as zf: zf.extractall(source_dir)\n",
        "cmd = [sys.executable, '-u', str(source_dir / 'train_graphnet_validation.py'),\n",
        "       '--out-dir', '/kaggle/working/graphnet-results',\n",
        "       '--source-holdout', 'enveda-np-examples',\n",
        f"       '--max-train-spectra', '{args.max_train_spectra}', '--epochs', '{args.epochs}',\n",
        f"       '--d-model', '{args.d_model}', '--layers', '{args.layers}', '--heads', '{args.heads}',\n",
        f"       '--batch-size', '{args.batch_size}', '--max-peaks', '{args.max_peaks}',\n",
        f"       '--hidden', '{args.hidden}', '--graph-layers', '{args.graph_layers}',\n",
        f"       '--negative-pool', '{args.negative_pool}', '--temperature', '{args.temperature}',\n",
        f"       '--fp-aux-weight', '{args.fp_aux_weight}', '--threads', '4', '--seed', '{args.seed}']\n",
        "subprocess.run(cmd, check=True)\n",
    ]
    if args.grouped_training:
        source.insert(-1, f"cmd.extend(['--grouped-training', '--group-batch-size', '{args.group_batch_size}', '--max-group-spectra', '{args.max_group_spectra}'])\n")
    notebook = {
        "cells": [
            {"cell_type": "markdown", "id": "graphnet-overview", "metadata": {}, "source": [
                "# CASMI26: Direct spectrum-to-graph contrastive ranker\n", "\n",
                ("This experiment trains one query embedding per molecule by averaging up to " + str(args.max_group_spectra) + " spectra before the listwise same-formula hard-negative loss. This aligns training with multi-spectrum inference and weights each molecule once per update. The auxiliary Morgan BCE remains per spectrum.\n\n" if args.grouped_training else "This experiment compares direct spectrum--molecular-graph compatibility against the current spectrum-to-fingerprint approach. A Transformer encodes each spectrum; a message-passing network encodes candidate atoms and bonds. The training objective uses listwise same-formula decoys, with Morgan fingerprint BCE as an auxiliary signal.\n\n"),
                "All `enveda-np-examples` identities are removed from training, and evaluation ranks each held-out truth against every structure with its exact formula.\n", "\n",
                "The result is an isomer-panel validation metric, not a leaderboard estimate. No checkpoint is transferred between Kaggle accounts.\n"
            ]},
            {"cell_type": "code", "id": "run-graphnet-validation", "execution_count": None,
             "metadata": {}, "outputs": [], "source": source},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11.0"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "spectrum_graph_validation.ipynb"), "w", encoding="utf-8") as fh:
        json.dump(notebook, fh, ensure_ascii=False, indent=1)
    metadata = {
        "id": args.kernel_id, "title": args.title,
        "code_file": "spectrum_graph_validation.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    with open(os.path.join(args.out, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)
    print(f"Wrote {os.path.abspath(os.path.join(args.out, 'spectrum_graph_validation.ipynb'))}")
    print(f"Embedded source bundle: {len(buf.getvalue()):,} bytes")


if __name__ == "__main__":
    main()
