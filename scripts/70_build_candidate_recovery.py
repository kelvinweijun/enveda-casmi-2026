"""Package the candidate-recovery scorer, which indexes fragments from competition inputs."""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from importlib import import_module
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PARENT=import_module('52_build_edit_submission')
COEFFICIENTS='varianceofx/casmi26-forward-edit-weights'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrated',action='store_true',help='Use recovery only on rows that calibration leaves unchanged')
    args=parser.parse_args()
    notebook,meta=PARENT.pinned_parent()
    assays=pd.read_csv(ROOT/'analog_research/neighbors/evaluation_labels.csv',usecols=['identity_group'])
    independent=pd.read_csv(ROOT/'analog_research/prospective_edits/paired_ranks.csv',usecols=['group'])
    blocked=sorted(set(map(int,assays.identity_group)) | set(map(int,independent.group)))
    if len(blocked)!=480:
        raise ValueError('The side-chain validation partition changed')
    weights=ROOT/'analog_research/forward480'
    checksums={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (weights/'forward_pos.npz',weights/'forward_neg.npz')}
    package=io.BytesIO()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as zipout:
        zipout.writestr('casmi/__init__.py','')
        zipout.writestr('identity_exclusions.json',json.dumps(blocked))
        for name in ('casmi/analogue_neighborhood.py','casmi/chemistry.py','casmi/fragment_swaps.py',
                     'casmi/forward_spectrum.py','casmi/rank_recovery.py','casmi/scoring_identity.py',
                     'scripts/69_apply_sidechain_restore.py'):
            zipout.write(ROOT/name,name)
    code=package.getvalue()
    payload=f'''import base64, hashlib, io, json, os, subprocess, sys, zipfile
from pathlib import Path
_data = base64.b64decode({base64.b64encode(code).decode()!r})
assert hashlib.sha256(_data).hexdigest() == {hashlib.sha256(code).hexdigest()!r}
_src = Path('/tmp/casmi_candidate_recovery')
with zipfile.ZipFile(io.BytesIO(_data)) as _z:
    _z.extractall(_src)
_inputs, _output_dir = Path('/kaggle/input'), Path(ROOT)
_scoring = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
_anchor = _output_dir/'submission.csv'
_pre = _output_dir/'submission_before_vt.csv'
_evidence = _output_dir/'frozen_candidate_evidence.parquet'
_catalog = next(p for p in _inputs.rglob('structures.parquet') if p.parent.name == 'casmi26-identity-disjoint-validation-folds')
_weights = next(p.parent for p in _inputs.rglob('forward_pos.npz') if 'casmi26-forward-edit-weights' in p.parts)
_hashes = {checksums!r}
for _file in (_weights/'forward_pos.npz',_weights/'forward_neg.npz'):
    assert hashlib.sha256(_file.read_bytes()).hexdigest() == _hashes[_file.name], _file
if _scoring:
    assert PIPELINE_DONE, 'Expected the pinned 0.509 parent pipeline'
if _scoring and not _pre.exists():
    (_output_dir/'candidate_recovery_audit.json').write_text(json.dumps({{'status':'virtual-product stage did not change the parent'}}))
else:
    _target = _anchor if _scoring else _output_dir/'candidate_recovery_smoke.csv'
    _command = [sys.executable,str(_src/'scripts/69_apply_sidechain_restore.py'),
         '--input',str(_anchor),'--before',str(_pre if _pre.exists() else _anchor),
         '--query',str(Path(COMP)/'test.parquet'),'--train',str(Path(COMP)/'train.parquet'),
         '--catalog',str(_catalog),'--identity-exclusions',str(_src/'identity_exclusions.json'),'--weights',str(_weights),
         '--output',str(_target),'--audit',str(_output_dir/'candidate_recovery_audit.json')]
    if _evidence.exists():
        _command.extend(['--main-evidence',str(_evidence)])
    if not _scoring:
        _command.extend(['--limit','4'])
    subprocess.run(_command,check=True)
'''
    extra=[PARENT.IDENTITY_TABLE,COEFFICIENTS]
    if args.calibrated:
        size=write_combined(notebook,meta,payload,extra)
    else:
        size=PARENT.write_overlay(notebook,meta,payload,'recover-candidates',ROOT/'kaggle_candidate_recovery',
                                  'CASMI26 Ranked Candidate Recovery','casmi26-ranked-candidate-recovery',extra)
    print(f'Packed {size} bytes',flush=True)


def write_combined(notebook, meta, recovery, extra):
    scorer=json.loads((ROOT/'kaggle_rank_calibration/notebook.ipynb').read_text(encoding='utf8'))
    calibration=next(c for c in scorer['cells'] if c.get('id')=='calibrated-same-formula-ranks')
    cell=import_module('39_build_anchor_shadow_notebook').code
    notebook['cells'].extend([
        cell('''from pathlib import Path
from shutil import copyfile
_joint_root = Path(ROOT)
_joint_parent = _joint_root / 'recovery_parent.csv'
_joint_submission = _joint_root / 'submission.csv'
copyfile(_joint_submission, _joint_parent)
''','preserve-parent'),
        cell(recovery,'recover-candidates'),
        cell('''_joint_recovery = _joint_root / 'recovery_result.csv'
_side_result = _joint_submission if _scoring else _joint_root / 'candidate_recovery_smoke.csv'
copyfile(_side_result, _joint_recovery)
copyfile(_joint_parent, _joint_submission)
''','preserve-recovery'),
        calibration,
    ])
    merge='''_joint_calibration = _joint_submission if _scoring else _joint_root / 'calibrated_format_smoke.csv'
_expected = 'applied' if _scoring else 'format selfcheck passed'
assert json.loads((_joint_root / 'rank_calibration_audit.json').read_text())['status'] == _expected
_base = pd.read_csv(_joint_parent, dtype=str, keep_default_na=False).set_index('molecule_id')
_main = pd.read_csv(_joint_calibration, dtype=str, keep_default_na=False).set_index('molecule_id')
_recovered = pd.read_csv(_joint_recovery, dtype=str, keep_default_na=False).set_index('molecule_id')
for _frame in (_base, _main, _recovered):
    assert _frame.index.is_unique and set(_frame.index) == set(_base.index) and list(_frame) == ['smiles']
_main = _main.reindex(_base.index)
_recovered = _recovered.reindex(_base.index)
_promoted = _main.smiles.ne(_base.smiles)
_repairs = ~_promoted & _recovered.smiles.ne(_base.smiles)
_main.loc[_repairs, 'smiles'] = _recovered.loc[_repairs, 'smiles']
assert _main.smiles.str.split(';').map(lambda x: 0 < len(x) <= 25 and all(x)).all()
_destination = _joint_submission if _scoring else _joint_root / 'combined_format_smoke.csv'
_temporary = _destination.with_suffix('.combined_tmp')
_main.to_csv(_temporary)
_temporary.replace(_destination)
_receipt = dict(molecules=len(_main), calibrated=int(_promoted.sum()),
                additional_recoveries=int(_repairs.sum()), status=_expected)
(_joint_root / 'combined_rank_audit.json').write_text(json.dumps(_receipt, indent=2) + chr(10))
print(json.dumps(_receipt), flush=True)
'''
    return PARENT.write_overlay(notebook,meta,merge,'combine-rankers',ROOT/'kaggle_calibrated_recovery',
                                'CASMI26 Calibrated Candidate Recovery','casmi26-calibrated-candidate-recovery',extra)


if __name__=='__main__':
    main()
