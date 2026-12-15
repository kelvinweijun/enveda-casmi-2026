"""Append the validated ranks 9–16 calibration to the scored parent."""
import argparse
import base64
import hashlib
import io
import zipfile
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = import_module('52_build_edit_submission')
CALIBRATOR = import_module('73_build_rank_calibration_submission')
notebook_cell = import_module('39_build_anchor_shadow_notebook').code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retain-head', action='store_true', help='Move a deep candidate to rank two on the scored parent')
    args = parser.parse_args()
    notebook, meta = PARENT.pinned_parent()
    if not args.retain_head:
        notebook['cells'].append(notebook_cell('''from pathlib import Path
from shutil import copyfile
_deep_parent = Path(ROOT) / 'submission_before_rank_calibration.csv'
copyfile(Path(ROOT) / 'submission.csv', _deep_parent)
''', 'save-precalibration-order'))
        notebook['cells'].append(notebook_cell(CALIBRATOR.calibration_cell(), 'calibrated-same-formula-ranks'))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / 'casmi/deep_ranking.py', 'casmi/deep_ranking.py')
        if args.retain_head:
            archive.writestr('casmi/__init__.py', '')
            archive.write(ROOT / 'casmi/shortlist_ranking.py', 'casmi/shortlist_ranking.py')
            archive.write(ROOT / 'analog_research/isomer_replay/scoring_policy.json', 'scoring_policy.json')
    package = buffer.getvalue()
    cell = f'''import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import pandas as pd
from rdkit import RDLogger

_retain_head = {args.retain_head!r}
_scoring = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
assert not _scoring or PIPELINE_DONE
_module_dir = Path('/tmp/casmi_deep_rank_two') if _retain_head else _src
_deep_bundle = base64.b64decode({base64.b64encode(package).decode('ascii')!r})
assert hashlib.sha256(_deep_bundle).hexdigest() == {hashlib.sha256(package).hexdigest()!r}
with zipfile.ZipFile(io.BytesIO(_deep_bundle)) as _deep_archive:
    _deep_archive.extractall(_module_dir)
if _retain_head:
    sys.path.insert(0,str(_module_dir))
    from casmi.shortlist_ranking import propose_promotions
    _weights = json.loads((_module_dir / 'scoring_policy.json').read_text())
from casmi.deep_ranking import deep_features, place_deep
RDLogger.DisableLog('rdApp.*')

_deep_root = Path(ROOT)
_calibrated_status = 'applied' if _scoring else 'format selfcheck passed'
_destination = _deep_root / ('submission.csv' if _scoring else 'deep_format_smoke.csv')
if _retain_head:
    _calibrated_file = _deep_root / 'submission.csv'
else:
    assert json.loads((_deep_root / 'rank_calibration_audit.json').read_text())['status'] == _calibrated_status
    _calibrated_file = _destination if _scoring else _deep_root / 'calibrated_format_smoke.csv'
_deep_table = pd.read_csv(_calibrated_file, dtype=str, keep_default_na=False)
assert _deep_table.molecule_id.is_unique and list(_deep_table) == ['molecule_id','smiles']
_deep_final = _deep_table.set_index('molecule_id').smiles.str.split(';').to_dict()
_count, _compared = 0, 0
if _scoring:
    _earlier = pd.read_csv(_deep_root/'submission_before_vt.csv',dtype=str,keep_default_na=False)
    assert _earlier.molecule_id.is_unique
    _deep_prior = _earlier.set_index('molecule_id').smiles.str.split(';').to_dict()
    _deep_initial = _deep_final
    if not _retain_head:
        _raw = pd.read_csv(_deep_parent,dtype=str,keep_default_na=False)
        assert _raw.molecule_id.is_unique
        _deep_initial = _raw.set_index('molecule_id').smiles.str.split(';').to_dict()
    _stage_table = pd.read_parquet(_deep_root/'frozen_candidate_evidence.parquet')
    _deep_pairs = deep_features(_deep_initial, _deep_prior, _stage_table, _deep_final)
    if _retain_head:
        _deep_pairs = _deep_pairs.loc[_deep_pairs.corroborated]
    _deep_winners = propose_promotions(_deep_pairs, _weights)
    assert _deep_winners['rank'].between(9,16).all()
    _deep_guesses = place_deep(_deep_final, _deep_winners, position=2 if _retain_head else 1)
    _count, _compared = len(_deep_winners), len(_deep_pairs)
    _deep_table['smiles'] = _deep_table.molecule_id.map(lambda mid: ';'.join(_deep_guesses[mid]))
else:
    _fixture = {{'example':['CCCCO'] + ['CC']*7 + ['CCOCC']}}
    _prior = {{'example':['CCOCC','CCCCO']}}
    _scores = pd.DataFrame([dict(molecule_id='example',smiles='CCOCC',main_rank=1,prefusion_rank=1,
                                 engine2_rank=1,ice=.4,gl=.6,library_max=.2)])
    _example_pairs = deep_features(_fixture,_prior,_scores,_fixture)
    assert _example_pairs['rank'].tolist() == [9]
    assert _example_pairs.corroborated.tolist() == [True]
    _position = 2 if _retain_head else 1
    assert place_deep(_fixture,_example_pairs,position=_position)['example'][_position-1] == 'CCOCC'
assert _deep_table.smiles.str.split(';').map(lambda row: 0 < len(row) <= 25 and all(row)).all()
if _retain_head:
    assert _deep_table.smiles.str.split(';').str[0].tolist() == [_deep_final[m][0] for m in _deep_table.molecule_id]
_temp = _destination.with_suffix('.deep_tmp')
_deep_table.to_csv(_temp,index=False)
_temp.replace(_destination)
_deep_audit = dict(status=_calibrated_status,molecules=len(_deep_table),
                   deeper_comparisons=_compared,deeper_promotions=_count,retained_first_guess=_retain_head)
(_deep_root/'deep_rank_audit.json').write_text(json.dumps(_deep_audit,indent=2)+chr(10))
print(json.dumps(_deep_audit),flush=True)
'''
    path, title, slug = ('kaggle_deep_rank_two', 'CASMI26 Deep Rank Two', 'casmi26-deep-rank-two') if args.retain_head else (
        'kaggle_deep_shortlist', 'CASMI26 Deeper Shortlist Calibration', 'casmi26-deeper-shortlist-calibration')
    size = PARENT.write_overlay(notebook, meta, cell, 'calibrated-deep-ranks', ROOT / path, title, slug, [])
    print(f'Packed {size} bytes', flush=True)


if __name__ == '__main__':
    main()
