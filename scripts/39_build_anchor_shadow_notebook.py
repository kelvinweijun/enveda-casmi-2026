"""Build a private labeled research run of the exact scoring pipeline."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from importlib import import_module
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from casmi.formula_evidence import FEATURES


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Could not patch exactly one occurrence of {old}")
    return source.replace(old, new, 1)


def assignment(source, name):
    matches = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    if len(matches) != 1:
        raise ValueError(f"Missing unique assignment {name}")
    return matches[0]


def replace_assignment(source, name, updated):
    node = assignment(source, name)
    return patch_once(source, ast.get_source_segment(source, node), f"{name} = {updated!r}")


def code(source, key):
    compile(source, f"shadow-{key}", "exec")
    return dict(cell_type="code", execution_count=None, id=key, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


def locate_cell(cells, marker):
    hits = [i for i, cell in enumerate(cells) if cell['cell_type'] == 'code' and marker in ''.join(cell['source'])]
    if len(hits) != 1:
        raise ValueError(f'Expected one notebook cell containing {marker!r}, found {hits}')
    return hits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=["487", "495", "509"], default="487")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--prospective", action="store_true", help="Run the 0.509 pipeline on the independent 144-molecule challenge")
    panels.add_argument('--archive-manifest', type=Path, help='Replay verified archive scans with the locked calibration')
    args = parser.parse_args()
    if (args.prospective or args.archive_manifest) and args.baseline != '509':
        parser.error('The prospective and archive panels require the 0.509 parent')
    if args.source is None:
        args.source = ROOT / {"487": "anchor_control_results/scored_source", "495": "kaggle_apex495pub",
                              "509": "analog_research/scored_parent"}[args.baseline]
    meta = json.loads((args.source / "kernel-metadata.json").read_text(encoding="utf-8"))
    notebook = json.loads((args.source / meta["code_file"]).read_text(encoding="utf-8"))
    cells = notebook["cells"]
    pinned = locate_cell(cells, 'FROZEN_B64 = ')
    source = "".join(cells[pinned]["source"])
    frozen = json.loads(base64.b64decode(ast.literal_eval(assignment(source, "FROZEN_B64").value)))
    for i, old, new in (
        (4, "DATA = locate_data_dir()", "DATA = Path(os.environ['CASMI_SHADOW_COMP'])"),
        (26, "COMP = os.path.dirname(find('test.parquet'))", "COMP = os.environ['CASMI_SHADOW_COMP']"),
        (28, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
         "assert comp == os.path.realpath(os.environ['CASMI_SHADOW_COMP'])"),
    ):
        current = "".join(frozen["cells"][i]["source"])
        edited = patch_once(current, old, new)
        compile(edited, f"shadow-frozen-{i}", "exec")
        frozen["cells"][i]["source"] = edited.splitlines(keepends=True)
    data = json.dumps(frozen, ensure_ascii=False).encode("utf-8")
    source = replace_assignment(source, "FROZEN_B64", base64.b64encode(data).decode("ascii"))
    source = replace_assignment(source, "FROZEN_SHA256", hashlib.sha256(data).hexdigest())
    if args.archive_manifest:
        source = import_module('52_build_edit_submission').compress_frozen_source(source)
    compile(source, "shadow-frozen-source", "exec")
    cells[pinned]["source"] = source.splitlines(keepends=True)

    paths = locate_cell(cells, "_ids = pd.read_parquet(COMP / 'test.parquet'")
    wrapper = "".join(cells[paths]["source"])
    wrapper = patch_once(wrapper, "_ids = pd.read_parquet(COMP / 'test.parquet'",
                         "COMP = Path(os.environ['CASMI_SHADOW_COMP'])\n_ids = pd.read_parquet(COMP / 'test.parquet'")
    compile(wrapper, "shadow-wrapper", "exec")
    cells[paths]["source"] = wrapper.splitlines(keepends=True)

    # This overlay otherwise discovers the real format-example data on Kaggle and silently changes zero rows.
    ext = locate_cell(cells, 'def _apex_extlib_overlay(')
    current = ''.join(cells[ext]['source'])
    start = current.index('    test_paths = sorted(')
    stop = current.index('    # Pre-parse query spectra', start)
    current = patch_once(current, current[start:stop], '''    test_paths = [Path(os.environ['CASMI_SHADOW_COMP']) / 'test.parquet']
    te = pd.read_parquet(test_paths[0])
    if set(te.molecule_id.astype(str)) != set(sub.molecule_id.astype(str)):
        raise RuntimeError('External library and anchor query IDs differ')

''')
    current = patch_once(current, 'audit = dict(molecules=len(sub), hits=hits_count,',
                         'audit = dict(query_path=str(test_paths[0]), query_ids_checked=True, molecules=len(sub), hits=hits_count,')
    compile(current, 'shadow-external-library', 'exec')
    cells[ext]['source'] = current.splitlines(keepends=True)
    if args.baseline in ('495', '509'):
        network = locate_cell(cells, 'def library_stage(spectra, inp, deadline=None)')
        current = ''.join(cells[network]['source'])
        # Both network lookups stay inside its input argument. All external assets stay on their original mount.
        current = patch_once(current, 'inp=str(globals().get("INPUT", "/kaggle/input")),',
                             'inp=str(COMP),')
        cells[network]['source'] = current.splitlines(keepends=True)
    if args.baseline == '509':
        # UNIQ still needs its fingerprint model on INPUT. Supply only the two contest-file overrides.
        train_lookup = 'train = sorted(Path(inp).rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]'
        for marker, old, new in (
            ('def ap_run(', 'ap_run(str(ROOT), str(INPUT), True,', 'ap_run(str(ROOT), str(COMP), True,'),
            ('_UNIQ_FP_RUNNER = ', 'inp=str(INPUT), pipeline_done=True,', 'inp=str(INPUT), test_path=COMP / "test.parquet", train_path=COMP / "train.parquet", pipeline_done=True,'),
            ('def npx_run(', train_lookup, 'train = Path(os.environ["CASMI_SHADOW_COMP"]) / "train.parquet"'),
            ('def ex_run(', train_lookup, 'train = Path(os.environ["CASMI_SHADOW_COMP"]) / "train.parquet"'),
            ('def _vt_overlay(', 'if not _vt_rerun or VT_CFG.get(\'LOUD\'):', 'if True:'),
        ):
            index = locate_cell(cells, marker)
            edited = patch_once(''.join(cells[index]['source']), old, new)
            compile(edited, f'shadow-509-{index}', 'exec')
            cells[index]['source'] = edited.splitlines(keepends=True)

    replay = ROOT / "fragment_evidence_results/replay/fragment_promotion_models.json"
    models = json.loads(replay.read_text(encoding="utf-8"))
    formula_dir = ROOT / "formula_retrieval_results/kaggle"
    formula = json.loads((formula_dir / "formula_retrieval_report.json").read_text(encoding="utf-8"))
    weights = formula["by_source"]["enveda-np-examples"]["formula_model_weights"]
    prior_queries = pd.read_csv(formula_dir / "formula_retrieval_queries.csv",
                                usecols=["source", "identity", "raw_key"], dtype=str)
    prior_queries = prior_queries.loc[prior_queries.source.ne("enveda-np-examples")]
    labels = json.loads((ROOT / "tools/_valmist/labels.json").read_text(encoding="utf-8"))
    used = set(labels.values()) | set(prior_queries.identity) | set(prior_queries.raw_key)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("casmi/__init__.py", "")
        for path in ("casmi/chemistry.py", "casmi/fragment_evidence.py", "casmi/fragment_promotion.py",
                     "casmi/formula_evidence.py", "casmi/formula_promotion.py", "casmi/scoring_identity.py",
                     "scripts/29_fragment_submission.py",
                     "scripts/36_formula_only_submission.py", "scripts/38_anchor_shadow_data.py"):
            zf.write(ROOT / path, path)
        if args.baseline == '495':
            for path in ("casmi/reference_consensus.py", "casmi/similarity.py", "casmi/spectrum.py",
                         "scripts/40_validate_reference_consensus.py"):
                zf.write(ROOT / path, path)
        zf.writestr("isomer.json", json.dumps(models))
        zf.writestr("formula.json", json.dumps({"weights": [weights[k] for k in FEATURES]}))
        zf.writestr("excluded_keys.json", json.dumps(sorted(used)))
        if args.prospective:
            manifest = pd.read_csv(ROOT / 'analog_research/prospective_edits/paired_ranks.csv',
                                   usecols=['molecule_id','group','source'])
            previous = pd.read_csv(ROOT / 'analog_research/neighbors/evaluation_labels.csv',usecols=['identity_group'])
            if len(manifest)!=144 or set(manifest.group) & set(previous.identity_group):
                raise ValueError('The prospective molecule identities differ from the independent benchmark')
            zf.writestr('fixed_panel.json',manifest.to_json(orient='records'))
        if args.archive_manifest:
            zf.write(args.archive_manifest, 'archive_manifest.json')
    packed = archive.getvalue()
    selection = []
    if args.prospective:
        selection = ['--fixed-panel', 'fixed_panel.json']
    if args.archive_manifest:
        selection = ['--archive-panel', 'archive_manifest.json']

    setup = f'''import base64, hashlib, importlib.metadata, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

_shadow_package = base64.b64decode({base64.b64encode(packed).decode()!r})
assert hashlib.sha256(_shadow_package).hexdigest() == {hashlib.sha256(packed).hexdigest()!r}
_shadow_src = Path("/tmp/casmi_shadow_source")
with zipfile.ZipFile(io.BytesIO(_shadow_package)) as _archive:
    _archive.extractall(_shadow_src)
_shadow_work = Path("/kaggle/working")
_shadow_data = Path("/tmp/casmi_shadow_competition")
_shadow_labels = Path("/tmp/casmi_shadow_labels.csv")
_shadow_slug = "enveda-CASMI26-molecule-id-mass-spectra"
_shadow_mount = next(p for p in (Path("/kaggle/input/competitions") / _shadow_slug,
                                 Path("/kaggle/input") / _shadow_slug) if (p / "train.parquet").is_file())
_shadow_fold = next(p for p in sorted(Path("/kaggle/input").rglob("structures.parquet"))
                    if p.parent.name == "casmi26-identity-disjoint-validation-folds")
try:
    _rdkit_version = importlib.metadata.version("rdkit")
except importlib.metadata.PackageNotFoundError:
    _rdkit_version = ""
if _rdkit_version.replace(".03.", ".3.") != "2026.3.3":
    _abi = f"cp{{sys.version_info.major}}{{sys.version_info.minor}}"
    _wheel = next(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{{_abi}}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(_wheel)], check=True)
_selected = {selection!r}
if _selected:
    _selected[1] = str(_shadow_src / _selected[1])
subprocess.run([sys.executable, _shadow_src / "scripts/38_anchor_shadow_data.py", "prepare",
                "--competition", _shadow_mount, "--identity-table", _shadow_fold, "--output", _shadow_data,
                "--report", _shadow_work / "shadow_data_report.json",
                "--excluded-calibration-keys", _shadow_src / "excluded_keys.json", "--restrict-test-adducts", *_selected], check=True)
shutil.move(_shadow_data / "labels.csv", _shadow_labels)
os.environ["CASMI_SHADOW_COMP"] = str(_shadow_data)
print((_shadow_work / "shadow_data_report.json").read_text(), flush=True)
'''
    finish = '''assert PIPELINE_DONE and OURS_BUNDLE != PUB_BUNDLE, "Full two-model anchor required"
_shadow_anchor = ROOT / "shadow_anchor.csv"
_shadow_queries = ROOT / "effective_query_spectra.parquet"
shutil.copy2(ROOT / "submission.csv", _shadow_anchor)
_formula_output = ROOT / "shadow_formula.csv"
run_stage([sys.executable, _shadow_src / "scripts/36_formula_only_submission.py", "apply",
           "--anchor", _shadow_anchor, "--queries", _shadow_queries, "--model", _shadow_src / "formula.json",
           "--output", _formula_output, "--report-path", ROOT / "shadow_formula_receipt.json",
           "--mode", "formula"], ROOT / "shadow_formula.log", "Score formula-only change", quiet=False)
_isomer_script = _shadow_src / "scripts/29_fragment_submission.py"
_isomer_request = ROOT / "shadow_neural_request.parquet"
run_stage([sys.executable, _isomer_script, "prepare", "--anchor", _shadow_anchor,
           "--queries", _shadow_queries, "--output", _isomer_request],
          ROOT / "shadow_request.log", "Prepare exact final candidates")
_shadow_neural = []
for _branch, _bundle in (("public", PUB_BUNDLE), ("v80", OURS_BUNDLE)):
    _scores = ROOT / f"shadow_neural_{_branch}.parquet"
    run_stage([sys.executable, CODE / "neural_scores.py", _bundle, "final_model.pt",
               _isomer_request, _shadow_queries, _scores, "cuda"], ROOT / f"shadow_neural_{_branch}.log",
              f"Rescore exact shadow candidates with {_branch}")
    _shadow_neural.append(_scores)
_answers = [f"anchor={_shadow_anchor}", f"formula={_formula_output}"]
for _name, _policy in (("isomer_broad", "calibrated_plausible"),
                       ("isomer_confirmed", "calibrated_plausible_confirmed")):
    _output = ROOT / f"shadow_{_name}.csv"
    run_stage([sys.executable, _isomer_script, "apply", "--anchor", _shadow_anchor,
               "--queries", _shadow_queries, "--requested", _isomer_request,
               "--public", _shadow_neural[0], "--second", _shadow_neural[1],
               "--models", _shadow_src / "isomer.json", "--policy", _policy, "--output", _output,
               "--audit-dir", ROOT / _name], ROOT / f"shadow_{_name}.log", f"Replay {_name}")
    _answers.append(f"{_name}={_output}")
run_stage([sys.executable, _shadow_src / "scripts/38_anchor_shadow_data.py", "score",
           "--labels", _shadow_labels, "--out", ROOT, *_answers], ROOT / "shadow_scoring.log",
          "Measure paired shadow performance", quiet=False)
'''
    verify_ext = '''_ext_receipt = json.loads((ROOT / 'apex_extlib_audit.json').read_text())
assert _ext_receipt['query_ids_checked'] and Path(_ext_receipt['query_path']).resolve() == (_shadow_data / 'test.parquet').resolve()
assert _ext_receipt['molecules'] == len(SAMPLE_IDS)
'''
    if args.baseline == '495':
        finish = '''assert PIPELINE_DONE and IS_RERUN and OURS_BUNDLE != PUB_BUNDLE, 'Full two-model anchor required'
assert _nnet_audit['status'] == 'applied', _nnet_audit
assert _f3_audit['status'] == 'applied', _f3_audit
assert _p5_audit['status'].startswith('applied'), _p5_audit
_shadow_anchor = ROOT / 'shadow_anchor.csv'
shutil.copy2(ROOT / 'submission.csv', _shadow_anchor)
run_stage([sys.executable, _shadow_src / 'scripts/38_anchor_shadow_data.py', 'score',
           '--labels', _shadow_labels, '--out', ROOT, f'anchor={_shadow_anchor}'],
          ROOT / 'shadow_scoring.log', 'Verify baseline molecule ranks')
run_stage([sys.executable, _shadow_src / 'scripts/40_validate_reference_consensus.py',
           '--train', _shadow_mount / 'train.parquet', '--groups', _shadow_fold,
           '--shadow', ROOT, '--out', ROOT / 'source_retrieval'],
          ROOT / 'shadow_source_retrieval.log', 'Test library matches on the ranked baseline', quiet=False)
'''
    if args.baseline == '509':
        finish = '''assert PIPELINE_DONE and IS_RERUN and OURS_BUNDLE != PUB_BUNDLE
stages = {k: v['status'] for k, v in dict(network=_nnet_audit, fr=_f3_audit, p5=_p5_audit,
          adduct=_ap_audit, uniqueness=_uniq_audit, natural_product=_npx_audit, enveda180=_ex_audit).items()}
for k, status in stages.items():
    assert status.startswith('applied') or (k == 'natural_product' and status.startswith('gate failed')), (k, status)
assert (ROOT / 'submission_before_vt.csv').is_file()
assert set(pd.read_csv(ROOT / 'submission.csv').molecule_id) == set(pd.read_parquet(_shadow_data / 'test.parquet', columns=['molecule_id']).molecule_id)
(ROOT / 'shadow509_stages.json').write_text(json.dumps(stages, indent=2))
shutil.copy2(ROOT / 'submission.csv', ROOT / 'shadow_anchor.csv')
run_stage([sys.executable, _shadow_src / 'scripts/38_anchor_shadow_data.py', 'score', '--labels', _shadow_labels,
           '--out', ROOT, 'anchor=' + str(ROOT / 'shadow_anchor.csv')], ROOT / 'shadow_scoring.log',
          'Score the complete 0.509 pipeline on held-out identities', quiet=False)
'''
    finish = verify_ext + finish
    for cell in cells:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    cells.insert(paths, code(setup, "prepare-shadow-panel"))
    cells.append(code(finish, "score-shadow-panel"))
    if args.archive_manifest:
        scoring = json.loads((ROOT / 'kaggle_rank_calibration/notebook.ipynb').read_text(encoding='utf-8'))
        calibrated = next(c for c in scoring['cells'] if c.get('id') == 'calibrated-same-formula-ranks')
        cells.append(code(''.join(calibrated['source']), 'locked-rank-calibration'))
        cells.append(code('''_calibration_audit = json.loads((ROOT / 'rank_calibration_audit.json').read_text())
assert _calibration_audit['status'] == 'applied', _calibration_audit
_calibrated_csv = ROOT / 'shadow_calibrated.csv'
shutil.copy2(ROOT / 'submission.csv', _calibrated_csv)
shutil.copy2(ROOT / 'shadow_anchor.csv', ROOT / 'submission.csv')
run_stage([sys.executable, _shadow_src / 'scripts/38_anchor_shadow_data.py', 'score',
           '--labels', _shadow_labels, '--out', ROOT, f'anchor={ROOT / "shadow_anchor.csv"}',
           f'calibrated={_calibrated_csv}'], ROOT / 'shadow_scoring.log',
          'Compare the locked calibrator on the archive panel', quiet=False)
''', 'score-locked-calibration'))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.baseline == '509':
        notebook['cells'] = [cell for cell in cells if cell['cell_type'] == 'code']
    formatting = {'separators': (',', ':')} if args.baseline == '509' else {'indent': 1}
    contents = json.dumps(notebook, ensure_ascii=False, **formatting).encode('utf-8') + b'\n'
    if len(contents) >= 1048576:
        raise ValueError(f'Notebook requires {len(contents):,} bytes, above the 1 MiB limit')
    (out / 'notebook.ipynb').write_bytes(contents)
    mount = "dmitriigluzdov/casmi26-identity-disjoint-validation-folds"
    meta = {k: meta[k] for k in ("dataset_sources", "kernel_sources", "competition_sources")}
    meta["dataset_sources"] = list(dict.fromkeys(meta["dataset_sources"] + [mount]))
    slug, title = (("casmi26-495-retrieval-shadow", "CASMI26 495 Retrieval Shadow") if args.baseline == '495' else
                   ("casmi26-anchor-shadow-validation", "CASMI26 Anchor Shadow Validation"))
    if args.baseline == '509':
        slug, title = 'casmi26-509-analogue-validation', 'CASMI26 509 Analogue Validation'
        if args.prospective:
            slug, title = 'casmi26-509-independent-validation', 'CASMI26 509 Independent Validation'
        if args.archive_manifest:
            slug, title = 'casmi26-509-archive-validation', 'CASMI26 509 Archive Validation'
    meta.update(id=f"training-owner-b/{slug}", title=title,
                code_file="notebook.ipynb", kernel_type="notebook", language="python", is_private=True,
                enable_gpu=True, enable_internet=False)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {meta['id']}; calibration exclusions {len(used)}")


if __name__ == "__main__":
    main()
