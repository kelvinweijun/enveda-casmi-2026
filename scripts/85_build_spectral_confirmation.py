"""Build an independent compact spectral-confirmation submission on the 0.509 parent."""
import argparse
import base64
import hashlib
import io
import zipfile
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = import_module('52_build_edit_submission')
WEIGHTS = 'varianceofx/casmi26-forward-edit-weights'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'analog_research/compact_models')
    parser.add_argument('--out', type=Path, default=ROOT / 'kaggle_spectral_confirmation')
    args = parser.parse_args()
    notebook, meta = PARENT.pinned_parent()
    buffer = io.BytesIO()
    ridge = ROOT / 'analog_research/forward480'
    fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (ridge / 'forward_pos.npz', ridge / 'forward_neg.npz')}
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('casmi/__init__.py', '')
        for name in ('analogue_neighborhood', 'forward_spectrum', 'energy_spectrum', 'isomer_matcher',
                     'compact_spectral', 'shortlist_ranking', 'deep_ranking', 'spectral_confirmation'):
            path = f'casmi/{name}.py'
            archive.write(ROOT / path, path)
        archive.write(ROOT / 'analog_research/isomer_replay/scoring_policy.json', 'scoring_policy.json')
        for name in ('compact_forward.npz', 'compact_direct.npz'):
            archive.write(args.models / name, name)
    package = buffer.getvalue()
    payload = f'''import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import pandas as pd
import torch
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

_spectral_dir = Path('/tmp/casmi_spectral_confirmation')
_package = base64.b64decode({base64.b64encode(package).decode('ascii')!r})
assert hashlib.sha256(_package).hexdigest() == {hashlib.sha256(package).hexdigest()!r}
with zipfile.ZipFile(io.BytesIO(_package)) as _zip:
    _zip.extractall(_spectral_dir)
sys.path.insert(0, str(_spectral_dir))
from casmi.compact_spectral import load_quantized, score_model as _compact_score
from casmi.deep_ranking import deep_features
from casmi.forward_spectrum import score_model as _ridge_score
from casmi.shortlist_ranking import propose_promotions
from casmi.spectral_confirmation import apply_positions, approved, score_agreement

RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(2)
_ridge_dir = next(p.parent for p in Path('/kaggle/input').rglob('forward_pos.npz')
                  if 'casmi26-forward-edit-weights' in p.parts)
for _file, _digest in {fingerprints!r}.items():
    assert hashlib.sha256((_ridge_dir / _file).read_bytes()).hexdigest() == _digest
_forward = _spectral_dir / 'compact_forward.npz'
_direct = _spectral_dir / 'compact_direct.npz'
_models = [('ridge', _ridge_score, _ridge_dir), ('forward', _compact_score, _forward),
           ('direct', _compact_score, _direct)]
_scoring = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
assert not _scoring or PIPELINE_DONE
_work = Path(ROOT)
_parent = _work / 'submission.csv'
_frame = pd.read_csv(_parent, dtype=str, keep_default_na=False)
assert list(_frame) == ['molecule_id', 'smiles'] and _frame.molecule_id.is_unique
_original = _frame.set_index('molecule_id').smiles.str.split(';').to_dict()
_counts = dict(molecules=len(_frame), examined=0, moved_to_first=0, moved_to_second=0)
if _scoring:
    _prior = pd.read_csv(_work/'submission_before_vt.csv',dtype=str,keep_default_na=False)
    assert _prior.molecule_id.is_unique
    _previous = _prior.set_index('molecule_id').smiles.str.split(';').to_dict()
    _frozen = pd.read_parquet(_work/'frozen_candidate_evidence.parquet')
    _features = deep_features(_original, _previous, _frozen, _original)
    _policy = json.loads((_spectral_dir/'scoring_policy.json').read_text())
    _proposals = propose_promotions(_features, _policy).merge(
        _features[['molecule_id','rank','corroborated']],on=['molecule_id','rank'],validate='one_to_one')
    _queries = pd.read_parquet(_work/'effective_query_spectra.parquet',columns=['molecule_id','adduct','precursor_mz',
                       'collision_energy_ev','instrument_type','ms2_mzs','ms2_normalized_intensities'])
    _queries['molecule_id'] = _queries.molecule_id.astype(str)
    assert set(_queries.molecule_id) == set(_original)
    _queries = _queries.loc[_queries.molecule_id.isin(_proposals.molecule_id)]
    with threadpool_limits(limits=2, user_api='blas'):
        _gaps = score_agreement(_original, _proposals, _queries, _models)
    _selected, _heads = approved(_proposals, _gaps)
    _result = apply_positions(_original, _proposals, _selected, _heads)
    assert all(_result[m][0] == _original[m][0] for m in _original if m not in _heads)
    _frame['smiles'] = _frame.molecule_id.map(lambda m: ';'.join(_result[m]))
    _counts.update(examined=len(_proposals), moved_to_first=len(_heads), moved_to_second=len(_selected-_heads))
else:
    assert load_quantized(_forward)[0] == 'forward' and load_quantized(_direct)[0] == 'direct'
    _test = pd.DataFrame([dict(molecule_id='example',rank=9,probability=.8,corroborated=False)])
    _test_gaps = pd.DataFrame({{f'{{n}}_analogue_{{p}}':[.1 if n != 'ridge' else 0.]
                               for n in ('ridge','forward','direct') for p in ('head','second')}}, index=['example'])
    _keep, _reorder = approved(_test,_test_gaps)
    assert _keep == _reorder == {{'example'}}
assert _frame.smiles.str.split(';').map(lambda s:0<len(s)<=25 and all(s)).all()
_target = _parent if _scoring else _work/'spectral_confirmation_format_smoke.csv'
_temp = _target.with_suffix('.spectral_tmp')
_frame.to_csv(_temp,index=False)
_temp.replace(_target)
_counts['status'] = 'applied' if _scoring else 'format selfcheck passed'
(_work/'spectral_confirmation_audit.json').write_text(json.dumps(_counts,indent=2)+chr(10))
print(json.dumps(_counts),flush=True)
'''
    size = PARENT.write_overlay(notebook, meta, payload, 'spectral-confirmation', args.out,
                                'CASMI26 Spectral Confirmation', 'casmi26-spectral-confirmation', [WEIGHTS])
    print(f'Packed both quantized models in a {size:,}-byte notebook', flush=True)


if __name__ == '__main__':
    main()
