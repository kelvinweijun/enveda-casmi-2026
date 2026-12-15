"""Build matched Varianceofx notebook ablations from the fetched 0.487 anchor."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi.formula_evidence import FEATURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "formula"])
    parser.add_argument("--anchor", type=Path, default=ROOT / "anchor_control_results/scored_source")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    input_meta = json.loads((args.anchor / "kernel-metadata.json").read_text(encoding="utf-8"))
    notebook = json.loads((args.anchor / input_meta["code_file"]).read_text(encoding="utf-8"))
    title = "CASMI26 Formula Control" if args.mode == "control" else "CASMI26 Formula Only"
    metadata = {name: input_meta[name] for name in ("dataset_sources", "kernel_sources", "competition_sources")}
    metadata.update(id="varianceofx/" + title.lower().replace(" ", "-"), title=title, code_file="notebook.ipynb",
                    language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=False)
    report = ROOT / "formula_retrieval_results/kaggle/formula_retrieval_report.json"
    by_feature = json.loads(report.read_text(encoding="utf-8"))["by_source"]["enveda-np-examples"]["formula_model_weights"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("casmi/__init__.py", "")
        for path in ("casmi/chemistry.py", "casmi/formula_evidence.py", "casmi/formula_promotion.py",
                     "scripts/36_formula_only_submission.py"):
            zf.write(ROOT / path, path)
        zf.writestr("model.json", json.dumps({"weights": [by_feature[key] for key in FEATURES]}))
    payload = buffer.getvalue()
    code = f'''import zipfile

_formula_payload = base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(_formula_payload).hexdigest() == {hashlib.sha256(payload).hexdigest()!r}
_formula_src = ROOT / "formula_only_source"
with zipfile.ZipFile(io.BytesIO(_formula_payload)) as bundle:
    bundle.extractall(_formula_src)
_formula_cmd = [sys.executable, _formula_src / "scripts/36_formula_only_submission.py"]
if not IS_RERUN:
    run_stage(_formula_cmd + ["selfcheck", "--report-path", ROOT / "formula_only_selfcheck.json"],
              ROOT / "formula_selfcheck.log", "Check formula swap and control", quiet=False)

if IS_RERUN:
    assert PIPELINE_DONE and OURS_BUNDLE != PUB_BUNDLE, "Full two-model anchor required"
    _anchor_before_formula = ROOT / "submission_before_formula.csv"
    shutil.copy2(ROOT / "submission.csv", _anchor_before_formula)
    run_stage(_formula_cmd + [
        "apply", "--anchor", _anchor_before_formula, "--queries", ROOT / "effective_query_spectra.parquet",
        "--model", _formula_src / "model.json", "--output", ROOT / "submission.csv",
        "--report-path", ROOT / "formula_only_submission_report.json", "--mode", {args.mode!r},
    ], ROOT / "formula_only_submission.log", "Run matched formula ablation", quiet=False)
    _formula_receipt = json.loads((ROOT / "formula_only_submission_report.json").read_text())
    assert _formula_receipt["rdkit"] == "2026.03.3" and _formula_receipt["candidate_sets_preserved"]
    assert hashlib.sha256((ROOT / "submission.csv").read_bytes()).hexdigest() == _formula_receipt["output_sha256"]
    if {args.mode!r} == "control":
        assert _formula_receipt["anchor_sha256"] == _formula_receipt["output_sha256"]
'''
    compile(code, "formula-only-cell", "exec")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    notebook["cells"].append({
        "cell_type": "code", "id": "formula-only-ablation", "execution_count": None,
        "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "notebook.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{metadata['id']} | {args.mode}")


if __name__ == "__main__":
    main()
