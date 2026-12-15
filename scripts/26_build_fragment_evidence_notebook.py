"""Build a private Kaggle notebook that fits fragment evidence on official data."""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle_fragment_evidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--include-pathways", action="store_true")
    mode.add_argument("--formula-retrieval", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    script = ("scripts/31_validate_formula_retrieval.py" if args.formula_retrieval
              else "scripts/25_validate_fragment_evidence.py")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("casmi/__init__.py", "")
        for name in ("casmi/chemistry.py", "casmi/fragment_evidence.py", script):
            bundle.write(ROOT / name, name)
        if args.formula_retrieval:
            bundle.write(ROOT / "casmi/formula_evidence.py", "casmi/formula_evidence.py")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    extra_flags = ["--include-pathways"] if args.include_pathways else []
    source = f'''from pathlib import Path
import base64, importlib.metadata, io, os, subprocess, sys, zipfile

try:
    version = importlib.metadata.version("rdkit")
except importlib.metadata.PackageNotFoundError:
    version = ""
if version.replace(".03.", ".3.") != "2026.3.3":
    abi = f"cp{{sys.version_info.major}}{{sys.version_info.minor}}"
    wheel = next(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{{abi}}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)], check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
competition = "{COMPETITION}"
paths = [Path("/kaggle/input/competitions") / competition, Path("/kaggle/input") / competition]
train = next(path / "train.parquet" for path in paths if (path / "train.parquet").is_file())
work = Path("/tmp/casmi_fragment_evidence")
work.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
    bundle.extractall(work)
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
command = [sys.executable, "-u", str(work / {script!r}),
           "--train", str(train), "--out", "/kaggle/working", "--workers", "4"] + {extra_flags!r}
print("RDKit", rdBase.rdkitVersion, "| competition train", train.stat().st_size, flush=True)
with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)
'''
    compile(source, "fragment_evidence.ipynb", "exec")
    title = ("CASMI26 Formula Retrieval Validation" if args.formula_retrieval else
             "CASMI26 Fragment Pathway Validation" if args.include_pathways else
             "CASMI26 Fragment Evidence Validation")
    protocol = ("Compare mass-based shortlists with a formula proposal model trained on other spectral "
                "libraries. A fixed structure scorer ranks each equal-budget shortlist."
                if args.formula_retrieval else
                "Compare fragment coverage with candidate-specific peak evidence and an identity-disjoint "
                "listwise fit evaluated on held-out spectral libraries.")
    notebook = {
        "cells": [
            {"cell_type": "markdown", "id": "protocol", "metadata": {}, "source": [
                f"# {title}\n",
                protocol + " The experiment uses the official training catalog without external checkpoints."
            ]},
            {"cell_type": "code", "id": "run-validation", "metadata": {}, "execution_count": None,
             "outputs": [], "source": source.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    (args.out / "fragment_evidence.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    metadata = {
        "id": "training-owner-b/" + title.lower().replace(" ", "-"),
        "title": title,
        "code_file": "fragment_evidence.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel"], "competition_sources": [COMPETITION],
        "kernel_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
