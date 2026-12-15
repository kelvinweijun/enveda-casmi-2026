"""Package a one-slot positional-isomer backup on the scored 0.509 parent."""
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
    notebook, meta = PARENT.pinned_parent()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as files:
        files.writestr('casmi/__init__.py', '')
        for module in ('analogue_neighborhood', 'chemistry', 'forward_spectrum', 'scoring_identity',
                       'shortlist_ranking', 'positional_isomers'):
            path = f'casmi/{module}.py'
            files.write(ROOT / path, path)
    zipped = archive.getvalue()
    models = ROOT / 'analog_research/forward480'
    fingerprints = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (models / 'forward_pos.npz', models / 'forward_neg.npz')}
    cell = f'''import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

_position_source = Path('/tmp/casmi_positional_backup')
_zipped = base64.b64decode({base64.b64encode(zipped).decode('ascii')!r})
assert hashlib.sha256(_zipped).hexdigest() == {hashlib.sha256(zipped).hexdigest()!r}
with zipfile.ZipFile(io.BytesIO(_zipped)) as _archive:
    _archive.extractall(_position_source)
sys.path.insert(0, str(_position_source))
from casmi.positional_isomers import proposal_rows, rank_with_ridge, relocate
from casmi.scoring_identity import connectivity
RDLogger.DisableLog('rdApp.*')
_model_path = next(p.parent for p in Path('/kaggle/input').rglob('forward_pos.npz')
                   if 'casmi26-forward-edit-weights' in p.parts)
for _name, _required in {fingerprints!r}.items():
    assert hashlib.sha256((_model_path / _name).read_bytes()).hexdigest() == _required
_is_hidden = bool(globals().get('IS_RERUN')) or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
assert (not _is_hidden) or PIPELINE_DONE
_parent = Path(ROOT) / 'submission.csv'
_frame = pd.read_csv(_parent, dtype=str, keep_default_na=False)
assert list(_frame) == ['molecule_id', 'smiles'] and _frame.molecule_id.is_unique
_anchor = _frame.set_index('molecule_id').smiles.str.split(';').to_dict()
_spectra = pd.read_parquet(Path(COMP) / 'test.parquet', columns=['molecule_id','adduct','precursor_mz',
                         'ms2_mzs','ms2_normalized_intensities'])
_spectra['molecule_id'] = _spectra.molecule_id.astype(str)
assert set(_anchor) == set(_spectra.molecule_id)
_valid = set(_anchor) if _is_hidden else set(list(_anchor)[:4])
_panel = _spectra.loc[_spectra.molecule_id.isin(_valid)]
_variants = proposal_rows({{m: s for m, s in _anchor.items() if m in _valid}})
assert len(relocate('Cc1ccc(O)cc1')) == 2
_additions = {{}}
if not _variants.empty:
    with threadpool_limits(limits=2, user_api='blas'):
        _scores = rank_with_ridge(_variants, _panel, _model_path)
    _ranked = _scores.sort_values(['spectrum', 'smiles'], ascending=[False, True])
    _additions = _ranked.drop_duplicates('molecule_id').set_index('molecule_id').smiles.to_dict()
for _mid, _winner in _additions.items():
    _old = _anchor[_mid]
    assert connectivity(_winner) not in {{connectivity(s) for s in _old}}
    _new = _old[:24] + [_winner]
    assert _new[:min(len(_old),24)] == _old[:24]
    _anchor[_mid] = _new
_frame['smiles'] = _frame.molecule_id.map(lambda m: ';'.join(_anchor[m]))
assert _frame.smiles.str.split(';').map(lambda p: 0 < len(p) <= 25 and all(p)).all()
_dest = _parent if _is_hidden else Path(ROOT) / 'positional_format_smoke.csv'
_temp = _dest.with_suffix('.positional_tmp')
_frame.to_csv(_temp, index=False)
_temp.replace(_dest)
_receipt = dict(molecules=len(_frame), investigated=len(_valid),
                proposed=len(_variants), additions=len(_additions), positions_1_to_24_preserved=True,
                status='applied' if _is_hidden else 'format selfcheck passed')
(Path(ROOT) / 'positional_backup_audit.json').write_text(json.dumps(_receipt, indent=2) + chr(10))
print(json.dumps(_receipt), flush=True)
'''
    size = PARENT.write_overlay(notebook, meta, cell, 'positional-isomer-backup', ROOT / 'kaggle_positional_backup',
                                'CASMI26 Positional Isomer Backup', 'casmi26-positional-isomer-backup', [WEIGHTS])
    print(f'Packed {size} bytes', flush=True)


if __name__ == '__main__':
    main()
