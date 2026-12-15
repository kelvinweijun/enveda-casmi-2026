"""Bundle local CASMI code into a self-contained Kaggle GPU notebook."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="casmi")
    parser.add_argument("--trainer", default="scripts/10_pairwise_source_validation.py")
    parser.add_argument("--out", default="kaggle_pairwise_train")
    parser.add_argument("--kernel-id", default="training-owner-a/casmi26-pairwise-fpnet-source-validation")
    parser.add_argument("--title", default="CASMI26 Pairwise FPNet Hard-Negative Validation")
    parser.add_argument("--pairwise-hard-pool", type=int, default=64)
    parser.add_argument("--pairwise-hard-fraction", type=float, default=0.75)
    parser.add_argument("--group-batch-size", type=int, default=16)
    parser.add_argument("--max-spectra-per-group", type=int, default=8)
    parser.add_argument("--pairwise-temperature", type=float, default=1.0)
    args = parser.parse_args()

    package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    package_path = os.path.join(package_root, args.package)
    trainer_path = os.path.join(package_root, args.trainer)
    if not os.path.isdir(package_path) or not os.path.isfile(trainer_path):
        raise FileNotFoundError("CASMI package or GPU trainer source not found")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(os.listdir(package_path)):
            if name.endswith(".py"):
                zf.write(os.path.join(package_path, name), arcname=f"casmi/{name}")
        zf.write(trainer_path, arcname="train_source_validation.py")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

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
        "source_dir = Path('/kaggle/working/pairwise_src')\n",
        "source_dir.mkdir(parents=True, exist_ok=True)\n",
        "with zipfile.ZipFile(io.BytesIO(bundle)) as archive:\n",
        "    archive.extractall(source_dir)\n",
        "env = os.environ.copy()\n",
        "env.setdefault('CASMI_FP_STREAM_BATCH', '32768')\n",
        "cmd = [sys.executable, '-u', str(source_dir / 'train_source_validation.py'),\n",
        "       '--output-dir', '/kaggle/working/pairwise-results',\n",
        "       '--source-holdout', 'enveda-np-examples',\n",
        "       '--max-train-spectra', '100000', '--epochs', '2',\n",
        "       '--d-model', '256', '--layers', '4', '--heads', '4',\n",
        "       '--batch-size', '128', '--max-peaks', '96',\n",
        "       '--pairwise-weight', '0.25', '--pairwise-k', '8',\n",
        f"       '--pairwise-hard-pool', '{args.pairwise_hard_pool}',\n",
        f"       '--pairwise-hard-fraction', '{args.pairwise_hard_fraction}',\n",
        "       '--pairwise-temperature', '1.0',\n",
        f"       '--group-batch-size', '{args.group_batch_size}',\n",
        f"       '--max-spectra-per-group', '{args.max_spectra_per_group}',\n",
        "       '--pairwise-margin', '0.5', '--threads', '4', '--seed', '2026']\n",
        "subprocess.run(cmd, check=True, env=env)\n",
    ]

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# CASMI26: Molecule-Grouped Hard-Negative FPNet\n",
                    "\n",
                    "Matched comparison: BCE, rowwise random pairwise, rowwise hard mining, hard-negative listwise softmax, and molecule-grouped hard mining. The listwise objective treats the true molecule and sampled same-formula decoys as one choice set, emphasizing plausible wrong isomers. The grouped objective averages logits across up to eight spectra from each molecule before applying same-formula pairwise loss. Hard mining selects six of eight negatives from a sampled exact-formula decoy pool and keeps two random. Every `enveda-np-examples` validation identity is purged from training. Formula-panel MRR isolates connectivity ranking; it is not a leaderboard estimate. The run reports paired bootstrap uncertainty for grouped versus rowwise hard mining.\n",
                    "\n",
                    "All model variants use the same network architecture and identity-disjoint source split. The grouped arm applies the pairwise objective to mean logits across multiple collision energies/adduct spectra for each molecule."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pairwise_source_validation.ipynb"), "w", encoding="utf-8") as f:
        json.dump(notebook, f, ensure_ascii=False, indent=1)
    metadata = {
        "id": args.kernel_id,
        "title": args.title,
        "code_file": "pairwise_source_validation.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    with open(os.path.join(args.out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Wrote self-contained Kaggle notebook to {os.path.abspath(args.out)}")
    print(f"Embedded source bundle: {len(buffer.getvalue()):,} compressed bytes")


if __name__ == "__main__":
    main()
