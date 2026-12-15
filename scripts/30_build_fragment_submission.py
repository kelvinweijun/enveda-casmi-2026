"""Build the Varianceofx fragment-rerank entry from the scored 0.487 notebook."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ANCHOR = ROOT / "kaggle_apex484v80"
POLICIES = {
    "broad": ("calibrated_plausible", "CASMI26 Fragment Swap Broad"),
    "confirmed": ("calibrated_plausible_confirmed", "CASMI26 Fragment Swap Confirmed"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=POLICIES)
    parser.add_argument("--models", type=Path, default=ROOT / "fragment_evidence_results/replay/fragment_promotion_models.json")
    parser.add_argument("--formula-prior", type=Path,
                        help="Report with the source-disjoint formula coefficients. Enables formula-first swaps.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy, title = POLICIES[args.variant]
    model = json.loads(args.models.read_text(encoding="utf-8"))["models"][policy]
    model_bundle = {"models": {policy: model}}
    if args.formula_prior:
        from casmi.formula_evidence import FEATURES

        fit = json.loads(args.formula_prior.read_text(encoding="utf-8"))["by_source"]["enveda-np-examples"]
        model_bundle["formula_prior_weights"] = [fit["formula_model_weights"][key] for key in FEATURES]
        title = title.replace("Fragment", "Formula Fragment")
    if model["columns"] != [0, 1, 2]:
        raise ValueError("Submission policies require the validated aggregate fragment features")
    notebook = json.loads((ANCHOR / "notebook.ipynb").read_text(encoding="utf-8"))
    metadata = json.loads((ANCHOR / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["id"] = "varianceofx/" + title.lower().replace(" ", "-")
    metadata["title"] = title
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("casmi/__init__.py", "")
        for relpath in ("casmi/chemistry.py", "casmi/fragment_evidence.py", "casmi/fragment_promotion.py",
                        "casmi/formula_evidence.py", "casmi/formula_promotion.py",
                        "scripts/29_fragment_submission.py"):
            bundle.write(ROOT / relpath, relpath)
        bundle.writestr("model.json", json.dumps(model_bundle))
    archive = buf.getvalue()
    encoded = base64.b64encode(archive).decode("ascii")
    sha256 = hashlib.sha256(archive).hexdigest()
    source = f'''import zipfile

_fragment_payload = base64.b64decode({encoded!r})
assert hashlib.sha256(_fragment_payload).hexdigest() == {sha256!r}
_fragment_src = ROOT / "fragment_source"
with zipfile.ZipFile(io.BytesIO(_fragment_payload)) as bundle:
    bundle.extractall(_fragment_src)
_fragment_script = _fragment_src / "scripts/29_fragment_submission.py"
_fragment_model = _fragment_src / "model.json"
_fragment_policy = {policy!r}
_fragment_cmd = [sys.executable, _fragment_script]
if not IS_RERUN:
    run_stage(_fragment_cmd + ["selfcheck", "--models", _fragment_model, "--policy", _fragment_policy,
              "--report-dir", ROOT], ROOT / "fragment_selfcheck.log", "Synthetic fragment swap check", quiet=False)

if PIPELINE_DONE:
    _fragment_queries = ROOT / "effective_query_spectra.parquet"
    _fragment_anchor = ROOT / "submission_before_fragment_swap.csv"
    _fragment_request = ROOT / "fragment_score_request.parquet"
    shutil.copy2(ROOT / "submission.csv", _fragment_anchor)
    if IS_RERUN:
        assert OURS_BUNDLE != PUB_BUNDLE, "The v80 second scorer is required"
        _fragment_ids = set(pd.read_parquet(_fragment_queries, columns=["molecule_id"]).molecule_id.astype(str))
        assert _fragment_ids == set(SAMPLE_IDS), "The scoring rerun requires all effective spectra"
    run_stage(_fragment_cmd + ["prepare", "--anchor", _fragment_anchor, "--queries", _fragment_queries,
              "--output", _fragment_request], ROOT / "fragment_prepare.log", "Prepare exact final candidate lists")
    _fragment_scores = []
    for _label, _bundle in (("public", PUB_BUNDLE), ("v80", OURS_BUNDLE)):
        _scored = ROOT / f"fragment_neural_{{_label}}.parquet"
        run_stage([sys.executable, CODE / "neural_scores.py", _bundle, "final_model.pt",
                   _fragment_request, _fragment_queries, _scored, "cuda"],
                  ROOT / f"fragment_neural_{{_label}}.log", f"Score final candidates with {{_label}}")
        _fragment_scores.append(_scored)
    run_stage(_fragment_cmd + [
        "apply", "--anchor", _fragment_anchor, "--queries", _fragment_queries, "--requested", _fragment_request,
        "--public", _fragment_scores[0], "--second", _fragment_scores[1], "--models", _fragment_model,
        "--policy", _fragment_policy, "--output", ROOT / "submission.csv", "--audit-dir", ROOT,
    ], ROOT / "fragment_submission.log", "Apply calibrated fragment swaps", quiet=False)
    _receipt = json.loads((ROOT / "fragment_submission_report.json").read_text())
    assert _receipt["candidate_sets_preserved"] and _receipt["rdkit"] == "2026.03.3", _receipt
    assert hashlib.sha256((ROOT / "submission.csv").read_bytes()).hexdigest() == _receipt["output_sha256"]
elif IS_RERUN:
    raise RuntimeError("Competition scoring requires the full anchor pipeline")
'''
    compile(source, "<fragment-submission-cell>", "exec")
    explanation = "When different formulas disagree, a source-trained model can choose a cross-formula challenger. " if args.formula_prior else ""
    notebook["cells"].extend([
        {"cell_type": "markdown", "metadata": {}, "id": "fragment-swap-description", "source": [
            "## Calibrated fragment swaps\n",
            explanation + "Rescore the anchor's final candidates with the same neural models, then consider a single swap "
            "with a same-formula challenger from ranks 2–5. The logistic coefficients come from the earlier "
            "labeled development archive. The notebook logs the final swap count and verifies the candidate sets."
        ]},
        {"cell_type": "code", "id": "fragment-swap-scoring", "metadata": {}, "execution_count": None,
         "outputs": [], "source": source.splitlines(keepends=True)},
    ])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / metadata["code_file"]).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{metadata['id']} | {policy} | bundle {sha256}")


if __name__ == "__main__":
    main()
