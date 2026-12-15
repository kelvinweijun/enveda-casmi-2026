"""Append a calibrated analogue overlay to the independently verified 0.509 Kaggle source."""
import argparse
import ast
import base64
import hashlib
import io
import json
import shutil
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDENTITY_TABLE = 'dmitriigluzdov/casmi26-identity-disjoint-validation-folds'


def pinned_parent():
    parent = ROOT / 'analog_research/scored_parent'
    meta = json.loads((parent/'kernel-metadata.json').read_text(encoding='utf8'))
    notebook = json.loads((parent/meta['code_file']).read_text(encoding='utf8'))
    incumbent = json.loads((ROOT/'kaggle_apex509/notebook.ipynb').read_text(encoding='utf8'))
    if [c['source'] for c in notebook['cells']] != [c['source'] for c in incumbent['cells']]:
        raise ValueError('Source differs from the pinned submitted notebook')
    return notebook, meta


def compress_frozen_source(source):
    assignment=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
    original=ast.literal_eval(assignment.value)
    packed=base64.b64encode(zlib.compress(original.encode('ascii'),9)).decode('ascii')
    assert zlib.decompress(base64.b64decode(packed)).decode('ascii')==original
    replacement=f"__import__('zlib').decompress(__import__('base64').b64decode({packed!r})).decode('ascii')"
    source=source.replace(ast.get_source_segment(source,assignment),'FROZEN_B64 = '+replacement,1)
    compile(source,'verified-parent-payload','exec')
    return source


def write_overlay(notebook, metadata, cell, cell_id, path, title, slug, extra_datasets):
    compile(cell, cell_id, 'exec')
    for node in notebook['cells']:
        if node['cell_type'] != 'code':
            continue
        node.update(outputs=[],execution_count=None)
        source=''.join(node['source'])
        if 'FROZEN_B64 = ' in source:
            node['source']=compress_frozen_source(source).splitlines(True)
    notebook['cells'].append(dict(cell_type='code',id=cell_id,metadata={},outputs=[],execution_count=None,
                                  source=cell.splitlines(True)))
    data=json.dumps(notebook,ensure_ascii=False,separators=(',',':')).encode('utf8')
    if len(data)>=1048576:
        raise ValueError(f'Notebook exceeds 1 MiB at {len(data)} bytes')
    path.mkdir(exist_ok=True)
    (path/'notebook.ipynb').write_bytes(data+b'\n')
    meta={k:metadata[k] for k in ('dataset_sources','competition_sources','kernel_sources')}
    meta['dataset_sources']=list(dict.fromkeys(meta['dataset_sources']+extra_datasets))
    meta.update(id=f'varianceofx/{slug}',title=title,code_file='notebook.ipynb',language='python',
                kernel_type='notebook',is_private=True,enable_internet=False,enable_gpu=True)
    (path/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward', action='store_true')
    parser.add_argument('--screening-reference',action='store_true')
    parser.add_argument('--additions-only',action='store_true')
    args = parser.parse_args()
    if args.screening_reference and not args.forward:
        parser.error('The expanded reference bank requires its calibrated forward placement')
    if args.additions_only and not args.screening_reference:
        parser.error('The additions-only rule applies to the expanded-reference notebook')
    notebook,meta=pinned_parent()
    policy = json.loads((ROOT / 'analog_research/targeted_edits/placement_policy.json').read_text())['selected']['params']
    if args.additions_only:
        policy['boost']=0
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('casmi/__init__.py', '')
        for p in ('casmi/chemistry.py', 'casmi/analogue_neighborhood.py', 'casmi/spectral_edits.py',
                  'casmi/edit_placement.py', 'scripts/51_apply_spectral_edits.py'):
            z.write(ROOT / p, p)
        if args.forward:
            z.write(ROOT / 'casmi/forward_spectrum.py','casmi/forward_spectrum.py')
            calibration = 'screening_fused_submission' if args.screening_reference else 'fused_submission'
            z.write(ROOT / 'analog_research'/calibration/'calibration.json','confidence.json')
        if args.screening_reference:
            z.write(ROOT / 'casmi/energy_references.py','casmi/energy_references.py')
    extension = ''
    if args.forward:
        stage = ROOT / 'analog_research/scoring_weights'
        stage.mkdir(exist_ok=True)
        hashes = {}
        for mode in ('pos','neg'):
            name = f'forward_{mode}.npz'
            source = ROOT / 'analog_research/forward480' / name
            shutil.copyfile(source,stage/name)
            hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        dmeta = dict(id='varianceofx/casmi26-forward-edit-weights',title='CASMI26 Forward Edit Weights',
                     licenses=[dict(name='other')],
                     description='Private team coefficients from training-owner-a forward-spectrum training version 3, for shared scoring under the Enveda CASMI 2026 competition rules.')
        (stage/'dataset-metadata.json').write_text(json.dumps(dmeta,indent=2),encoding='utf8')
        if {p.name for p in stage.iterdir()} != set(hashes) | {'dataset-metadata.json'}:
            raise ValueError('Unexpected file in private weights staging folder')
        extension = f"""_weights = next(p.parent for p in Path('/kaggle/input').rglob('forward_pos.npz')
                if p.parent.name == 'casmi26-forward-edit-weights' or 'casmi26-forward-edit-weights' in p.parts)
for _file, _sha in {hashes!r}.items():
    assert hashlib.sha256((_weights / _file).read_bytes()).hexdigest() == _sha, _file
_edit_cmd += ['--forward-dir', str(_weights), '--confidence', str(_edit_src / 'confidence.json')]
"""
        if args.screening_reference:
            extension += "_edit_cmd.append('--screening-reference')\n"
    payload = archive.getvalue()
    cell = f'''# Candidate-generation overlay by the varianceofx team. Parent credits remain in the original cells.
import base64, hashlib, io, subprocess, sys, time, zipfile
from pathlib import Path
_edit_src = Path('/tmp/casmi_spectral_edit')
_edit_blob = base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(_edit_blob).hexdigest() == {hashlib.sha256(payload).hexdigest()!r}
with zipfile.ZipFile(io.BytesIO(_edit_blob)) as _zip:
    _zip.extractall(_edit_src)
_edit_table = next(p for p in Path('/kaggle/input').rglob('structures.parquet')
                   if p.parent.name == 'casmi26-identity-disjoint-validation-folds')
_edit_rerun = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
if _edit_rerun:
    assert PIPELINE_DONE, 'Expected the scored parent pipeline to complete'
_edit_sub = Path(ROOT) / 'submission.csv'
_edit_out = _edit_sub if _edit_rerun else Path(ROOT) / 'edit_format_smoke.csv'
_edit_cmd = [sys.executable, str(_edit_src / 'scripts/51_apply_spectral_edits.py'),
             '--input', str(_edit_sub), '--query', str(Path(COMP) / 'test.parquet'), '--train', str(Path(COMP) / 'train.parquet'),
             '--catalog', str(_edit_table), '--output', str(_edit_out), '--audit', str(Path(ROOT) / 'edit_audit.json'),
             '--lock', {str(policy['lock'])!r}, '--boost', {str(policy['boost'])!r}] + {(['--tail'] if policy['tail'] else [])!r}
if not _edit_rerun:
    _edit_cmd += ['--limit', '4']
{extension}
subprocess.run(_edit_cmd, check=True)
'''
    name = 'kaggle_forward_analogue_edits' if args.forward else 'kaggle_measured_edits'
    if args.screening_reference:
        name = 'kaggle_expanded_analogue_edits'
    if args.additions_only:
        name = 'kaggle_expanded_analogue_additions'
    slug, title = 'casmi26-measured-analogue-edits', 'CASMI26 Measured Analogue Edits'
    assets=[IDENTITY_TABLE]
    if args.forward:
        assets.append('varianceofx/casmi26-forward-edit-weights')
        slug,title='casmi26-forward-analogue-edits','CASMI26 Forward Analogue Edits'
    if args.screening_reference:
        slug,title='casmi26-expanded-analogue-edits','CASMI26 Expanded Analogue Edits'
    size=write_overlay(notebook,meta,cell,'measured-spectral-edits',ROOT/name,title,slug,assets)
    print(f'Packed {size} bytes with policy {policy}',flush=True)


if __name__ == '__main__':
    main()
