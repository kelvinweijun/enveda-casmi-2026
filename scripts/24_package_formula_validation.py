"""Package inputs and a self-contained GPU kernel for formula graph validation."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / "kaggle_formula_validation_assets"
KERNEL_DIR = ROOT / "kaggle_formula_conditioned_validation"
ASSET_ID = "training-owner-b/casmi26-fcv-assets"
KERNEL_ID = "training-owner-b/casmi26-formula-graph-validation"


def link_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == source.stat().st_size:
            return
        destination.unlink()
    shutil.copy2(source, destination)


def main() -> None:
    if ASSET_DIR.exists() or KERNEL_DIR.exists():
        raise FileExistsError("Remove or rename the existing staging folder before packaging")
    ASSET_DIR.mkdir()
    (ASSET_DIR / "artifacts").mkdir()
    (ASSET_DIR / "graphnet").mkdir()
    (ASSET_DIR / "casmi").mkdir()
    (ASSET_DIR / "scripts").mkdir()

    # Rebuild the spectral library against Kaggle's current competition input
    # in the notebook instead of uploading the stale 595 MB local cache.
    assets = ["pool.npz", "ranker.joblib", "fpnet.pt", "pairwise-smoke-data.parquet"]
    for name in assets:
        link_file(ROOT / "artifacts" / name, ASSET_DIR / "artifacts" / name)
    link_file(
        ROOT / "pulled_graphnet_seed27" / "graphnet-results" / "spectrum_graph_ranker.pt",
        ASSET_DIR / "graphnet" / "spectrum_graph_ranker.pt",
    )
    for source in sorted((ROOT / "casmi").glob("*.py")):
        link_file(source, ASSET_DIR / "casmi" / source.name)
    for name in ("_common.py", "23_graphnet_formula_conditioned_validation.py"):
        link_file(ROOT / "scripts" / name, ASSET_DIR / "scripts" / name)

    metadata = {
        "title": "CASMI26 Formula Graph Validation Assets",
        "id": ASSET_ID,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
        "description": (
            "Private, derived caches, source-heldout panel and graph checkpoint for a "
            "reproducible CASMI26 formula-conditioned reranking validation on training-owner-b."
        ),
        "keywords": ["casmi26", "mass-spectrometry", "molecular-graphs", "validation"],
    }
    (ASSET_DIR / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    files = [
        {"path": str(p.relative_to(ASSET_DIR)), "bytes": p.stat().st_size}
        for p in sorted(ASSET_DIR.rglob("*")) if p.is_file()
    ]
    (ASSET_DIR / "asset-manifest.json").write_text(
        json.dumps({"competition_train_bytes": 3033286496, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )

    KERNEL_DIR.mkdir()
    kernel_metadata = {
        "id": KERNEL_ID,
        "title": "CASMI26 Formula-Conditioned Graph Validation",
        "code_file": "formula_conditioned_validation.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            ASSET_ID,
        ],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata, indent=2) + "\n", encoding="utf-8"
    )

    setup = r'''from pathlib import Path
import importlib.metadata, os, shutil, subprocess, sys

try:
    rdkit_version = importlib.metadata.version("rdkit")
except importlib.metadata.PackageNotFoundError:
    rdkit_version = ""
if rdkit_version.replace(".03.", ".3.") != "2026.3.3":
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    assert wheels, f"Pinned RDKit 2026.03.3 wheel not found for {tag}"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", str(wheels[0])])
from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
import torch
assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator"
print("RDKit:", rdBase.rdkitVersion)
print("GPU:", torch.cuda.get_device_name(0))
'''
    run = r'''from pathlib import Path
import os, shutil, subprocess, sys

asset_roots = [p for p in Path("/kaggle/input").glob("casmi26-fcv-assets")]
assert len(asset_roots) == 1, f"Expected private asset dataset, found: {asset_roots}"
assets = asset_roots[0]
code_root = Path("/kaggle/working/casmi_src")
if code_root.exists():
    shutil.rmtree(code_root)
code_root.mkdir(parents=True)
shutil.copytree(assets / "casmi", code_root / "casmi")
shutil.copytree(assets / "scripts", code_root / "scripts")
artifact_dir = code_root / "artifacts"
artifact_dir.mkdir()
for source in (assets / "artifacts").iterdir():
    if source.is_file():
        shutil.copy2(source, artifact_dir / source.name)
os.environ["CASMI_TRUST_CACHE"] = "1"
cmd = [sys.executable, "scripts/23_graphnet_formula_conditioned_validation.py",
       "--panel", str(assets / "artifacts/pairwise-smoke-data.parquet"),
       "--checkpoint", str(assets / "graphnet/spectrum_graph_ranker.pt"),
       "--out", "/kaggle/working/graphnet_formula_conditioned_validation",
       "--threads", "4", "--batch-size", "128", "--graph-batch-size", "512",
       "--skip-fragmentation"]
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=code_root, check=True)
report = Path("/kaggle/working/graphnet_formula_conditioned_validation.json")
print(report.read_text())
'''
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# CASMI26 source-heldout formula-conditioned graph validation\n",
                "\n",
                "This private GPU run evaluates a direct spectrum-to-molecular-graph ranker "
                "inside same-formula candidates from the end-to-end retrieval pipeline. "
                "All source-panel metric identities are purged from spectral retrieval. "
                "The fast diagnostic disables MetFrag; it is a screening result and must be "
                "followed by a full-feature run before any submission claim.\n"
            ]},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": setup.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": run.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11.0"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (KERNEL_DIR / "formula_conditioned_validation.ipynb").write_text(
        json.dumps(notebook, indent=1) + "\n", encoding="utf-8"
    )
    print(f"Assets: {ASSET_DIR}")
    print(f"Kernel: {KERNEL_DIR}")
    print(f"Asset payload: {sum(x['bytes'] for x in files):,} bytes across {len(files)} files")


if __name__ == "__main__":
    main()
