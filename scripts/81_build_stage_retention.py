"""Package the verified calibrator with a corroborated pre-overlay candidate backup."""
import base64
import hashlib
import io
import json
import zipfile
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = import_module('52_build_edit_submission')


def main():
    notebook, meta = PARENT.pinned_parent()
    calibration = json.loads((ROOT / 'kaggle_rank_calibration/notebook.ipynb').read_text(encoding='utf-8'))
    notebook['cells'].append(next(c for c in calibration['cells'] if c.get('id') == 'calibrated-same-formula-ranks'))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for module in ('scoring_identity', 'stage_retention'):
            path = f'casmi/{module}.py'
            archive.write(ROOT / path, path)
    packaged = buffer.getvalue()
    cell = f'''import base64, hashlib, io, json, zipfile
from pathlib import Path
import pandas as pd

# Use the same module directory as the pinned calibration cell.
_source_dir = Path('/tmp/casmi_shortlist_calibration')
_package = base64.b64decode({base64.b64encode(packaged).decode('ascii')!r})
assert hashlib.sha256(_package).hexdigest() == {hashlib.sha256(packaged).hexdigest()!r}
with zipfile.ZipFile(io.BytesIO(_package)) as _zip:
    _zip.extractall(_source_dir)
from casmi.stage_retention import retain_candidates

_root = Path(ROOT)
_status = 'applied' if _scoring else 'format selfcheck passed'
assert json.loads((_root / 'rank_calibration_audit.json').read_text())['status'] == _status
_submission = _root / ('submission.csv' if _scoring else 'calibrated_format_smoke.csv')
_base = pd.read_csv(_submission, dtype=str, keep_default_na=False)
assert list(_base) == ['molecule_id','smiles'] and _base.molecule_id.is_unique
_final = _base.set_index('molecule_id').smiles.str.split(';').to_dict()
_restored = set()
if _scoring:
    _before = pd.read_csv(_root/'submission_before_vt.csv', dtype=str, keep_default_na=False)
    assert _before.molecule_id.is_unique and set(_before.molecule_id) == set(_base.molecule_id)
    _previous = _before.set_index('molecule_id').smiles.str.split(';').to_dict()
    _signals = pd.read_parquet(_root/'frozen_candidate_evidence.parquet',
                              columns=['molecule_id','smiles','main_rank','prefusion_rank','ice','gl'])
    _ranked, _restored = retain_candidates(_final, _previous, _signals)
    _base['smiles'] = _base.molecule_id.map(lambda m:';'.join(_ranked[m]))
else:
    _trial = pd.DataFrame([dict(molecule_id='molecule', smiles='CCOCC', main_rank=1,
                                prefusion_rank=1, ice=.41, gl=.62)])
    _initial = {{'molecule':['CCCCO','CCC(C)O']}}
    _ranked, _confirmed = retain_candidates(_initial, {{'molecule':['CCOCC']}}, _trial)
    assert _ranked == {{'molecule':['CCCCO','CCOCC','CCC(C)O']}} and _confirmed == {{'molecule'}}
assert _base.smiles.str.split(';').map(lambda x:0<len(x)<=25 and all(x)).all()
assert _base.smiles.str.split(';').str[0].tolist() == [_final[m][0] for m in _base.molecule_id]
_dest = _submission if _scoring else _root / 'stage_retention_format_smoke.csv'
_pending = _dest.with_suffix('.stage_retention_tmp')
_base.to_csv(_pending, index=False)
_pending.replace(_dest)
_audit = dict(status=_status, molecules=len(_base), restored=len(_restored), first_rank_preserved=True)
(_root/'stage_retention_audit.json').write_text(json.dumps(_audit,indent=2)+chr(10))
print(json.dumps(_audit),flush=True)
'''
    size = PARENT.write_overlay(notebook, meta, cell, 'retain-early-candidate', ROOT / 'kaggle_stage_retention',
                                'CASMI26 Retain Corroborated Candidates', 'casmi26-retain-corroborated-candidates', [])
    print(f'Packed {size} bytes', flush=True)


if __name__ == '__main__':
    main()
