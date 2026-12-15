"""Build the calibrated same-formula ranker on the scored parent notebook."""
import base64
import hashlib
import io
import json
import zipfile
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = import_module('52_build_edit_submission')


def calibration_cell():
    policy = ROOT/'analog_research/isomer_replay/scoring_policy.json'
    weights = json.loads(policy.read_text())
    if weights['training_molecules'] != 240:
        raise ValueError('Expected the two identity-disjoint calibration panels')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('casmi/__init__.py', '')
        archive.write(ROOT/'casmi/shortlist_ranking.py', 'casmi/shortlist_ranking.py')
        archive.write(policy, 'scoring_policy.json')
    bundle = buffer.getvalue()
    return f'''import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import pandas as pd
from rdkit import RDLogger
_packed = base64.b64decode({base64.b64encode(bundle).decode()!r})
assert hashlib.sha256(_packed).hexdigest() == {hashlib.sha256(bundle).hexdigest()!r}
_src = Path('/tmp/casmi_shortlist_calibration')
with zipfile.ZipFile(io.BytesIO(_packed)) as _archive:
    _archive.extractall(_src)
sys.path.insert(0,str(_src))
from casmi.shortlist_ranking import FEATURES, molecular_formula, propose_promotions, stage_features
RDLogger.DisableLog('rdApp.*')
_weights = json.loads((_src/'scoring_policy.json').read_text())
_wd = Path(ROOT)
_scoring = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
_before, _core = _wd/'submission_before_vt.csv', _wd/'frozen_candidate_evidence.parquet'
_sub = _wd/'submission.csv'
_dest = _sub if _scoring else _wd/'calibrated_format_smoke.csv'
_result = pd.read_csv(_sub,dtype=str,keep_default_na=False)
assert _result.molecule_id.is_unique and len(_result)>0 and list(_result)==['molecule_id','smiles']
_audit = dict(molecules=len(_result),promotions=0)
if _scoring:
    assert PIPELINE_DONE, 'The verified 0.509 parent must run before the calibration'
else:
    _fixture = pd.DataFrame([dict(molecule_id='example',smiles=s,main_rank=i,engine2_rank=i,
                                  prefusion_rank=i,ice=.2,gl=.3,library_max=.4)
                             for i,s in enumerate(['CCCO','CCOC'],1)])
    _sample = {{'example':['CCCO','CCOC']}}
    _signals = stage_features(_sample,_sample,_fixture)
    _unit_policy = dict(features=FEATURES,mean=[0.]*len(FEATURES),scale=[1.]*len(FEATURES),
                        coefficients=[0.]*len(FEATURES),intercept=2.,threshold=.67)
    assert len(_signals)==1 and propose_promotions(_signals,_unit_policy)['rank'].tolist()==[2]
    _audit['scorer_selfcheck'] = True
if _before.is_file() and _core.is_file() and _scoring:
    _previous = pd.read_csv(_before,dtype=str,keep_default_na=False).set_index('molecule_id').smiles.str.split(';').to_dict()
    _anchor = _result.set_index('molecule_id').smiles.str.split(';').to_dict()
    assert set(_anchor)==set(_previous)
    _signals = stage_features(_anchor,_previous,pd.read_parquet(_core))
    _keep = propose_promotions(_signals,_weights)
    for _mid,_rank,_probability in _keep.itertuples(index=False,name=None):
        _list = _anchor[_mid]
        _winner = _list.pop(_rank-1)
        assert molecular_formula(_winner)==molecular_formula(_list[0])
        _list.insert(0,_winner)
    _result['smiles'] = _result.molecule_id.map(lambda m:';'.join(_anchor[m]))
    _audit.update(status='applied',comparisons=len(_signals),promotions=len(_keep))
else:
    _audit['status'] = 'referenced stages unavailable' if _scoring else 'format selfcheck passed'
assert _result.smiles.str.split(';').map(lambda x:0<len(x)<=25 and all(x)).all()
_tmp = _dest.with_suffix('.calibrated_tmp')
_result.to_csv(_tmp,index=False)
_tmp.replace(_dest)
(_wd/'rank_calibration_audit.json').write_text(json.dumps(_audit,indent=2)+chr(10))
print(json.dumps(_audit),flush=True)
'''


def main():
    notebook, meta = PARENT.pinned_parent()
    payload = calibration_cell()
    amount = PARENT.write_overlay(notebook, meta, payload, 'calibrated-same-formula-ranks',
                                  ROOT/'kaggle_rank_calibration', 'CASMI26 Calibrated Isomer Ranks',
                                  'casmi26-calibrated-isomer-ranks', [])
    print(f'Packed {amount} bytes without any additional Kaggle datasets', flush=True)


if __name__=='__main__':
    main()
