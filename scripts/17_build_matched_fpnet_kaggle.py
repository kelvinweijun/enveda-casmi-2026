"""Package a comparable FPNet hard-negative baseline for Kaggle GPU validation."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import zipfile


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="kaggle_matched_fpnet")
    p.add_argument("--kernel-id", default="training-owner-a/casmi26-matched-fpnet-validation")
    p.add_argument("--title", default="CASMI26 Matched FPNet Validation")
    p.add_argument("--max-train-spectra", type=int, default=100000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-peaks", type=int, default=96)
    p.add_argument("--negative-pool", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package = os.path.join(root, "casmi")
    trainer = os.path.join(root, "scripts", "16_matched_fpnet_source_validation.py")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(os.listdir(package)):
            if name.endswith(".py"):
                zf.write(os.path.join(package, name), arcname=f"casmi/{name}")
        zf.write(trainer, arcname="train_matched_fpnet.py")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    src = [
        "from pathlib import Path\n",
        "import base64, importlib.metadata, io, os, subprocess, sys, zipfile\n",
        "try: version = importlib.metadata.version('rdkit')\n",
        "except importlib.metadata.PackageNotFoundError: version = ''\n",
        "if version.replace('.03.', '.3.') != '2026.3.3':\n",
        "    tag=f'cp{sys.version_info.major}{sys.version_info.minor}'\n",
        "    wheels=sorted(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{tag}-*.whl'))\n",
        "    assert wheels, f'Attach the RDKit 2026.03.3 offline wheel for {tag}.'\n",
        "    subprocess.check_call([sys.executable,'-m','pip','install','--no-index','--no-deps','-q',str(wheels[0])])\n",
        "from rdkit import rdBase\n",
        "assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion\n",
        "import torch\n",
        "assert torch.cuda.is_available(), 'Enable GPU accelerator'\n",
        "print('RDKit:',rdBase.rdkitVersion,'GPU:',torch.cuda.get_device_name(0))\n",
        f"bundle=base64.b64decode({encoded!r})\n",
        "src_dir=Path('/kaggle/working/matched_fpnet_src'); src_dir.mkdir(parents=True,exist_ok=True)\n",
        "with zipfile.ZipFile(io.BytesIO(bundle)) as z: z.extractall(src_dir)\n",
        "cmd=[sys.executable,'-u',str(src_dir/'train_matched_fpnet.py'),\n",
        "     '--out-dir','/kaggle/working/matched-fpnet-results',\n",
        "     '--source-holdout','enveda-np-examples',\n",
        f"     '--max-train-spectra','{a.max_train_spectra}','--epochs','{a.epochs}',\n",
        f"     '--d-model','{a.d_model}','--layers','{a.layers}','--heads','{a.heads}',\n",
        f"     '--batch-size','{a.batch_size}','--max-peaks','{a.max_peaks}',\n",
        f"     '--negative-pool','{a.negative_pool}','--seed','{a.seed}','--threads','4']\n",
        "subprocess.run(cmd,check=True)\n",
    ]
    notebook = {"cells": [
        {"cell_type": "markdown", "id": "matched-fpnet-overview", "metadata": {}, "source": [
            "# CASMI26 matched hard-negative FPNet baseline\n", "\n",
            "Retrains the spectrum-to-Morgan FPNet with the same 100k spectra, two epochs, 128-dimensional 3-layer spectrum encoder, and same-formula hard-negative pool as the direct graph ranker. It uses the refreshed competition train data and the same source-held-out identities. This provides an apples-to-apples panel comparison.\n"]},
        {"cell_type": "code", "id": "run-matched-fpnet", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11.0"}},
        "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(a.out, exist_ok=True)
    code_file = "matched_fpnet_validation.ipynb"
    with open(os.path.join(a.out, code_file), "w", encoding="utf-8") as f:
        json.dump(notebook, f, ensure_ascii=False, indent=1)
    metadata = {"id": a.kernel_id, "title": a.title, "code_file": code_file,
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_internet": False,
                "dataset_sources": ["metric/rdkit-2026-3-3-wheel"],
                "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
                "kernel_sources": []}
    with open(os.path.join(a.out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote {os.path.abspath(os.path.join(a.out, code_file))}")
    print(f"Embedded source bundle: {len(buf.getvalue()):,} bytes")


if __name__ == "__main__":
    main()
