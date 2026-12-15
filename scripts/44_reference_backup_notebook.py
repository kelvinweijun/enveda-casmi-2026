"""Build and run a single rank-2 spectral-library overlay on the verified 0.495 submission."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def apply(train, queries, anchor, evidence, output, report):
    import pandas as pd
    from rdkit import RDLogger, rdBase
    from casmi.reference_consensus import apply_policy, scan_library

    RDLogger.DisableLog('rdApp.*')
    frame = pd.read_csv(anchor, dtype=str, keep_default_na=False)
    query = pd.read_parquet(queries)
    query['molecule_id'] = query.molecule_id.astype(str)
    ev = pd.read_parquet(evidence, columns=['molecule_id', 'library_max', 'smiles', 'metric_key'])
    if list(frame.columns) != ['molecule_id', 'smiles'] or not frame.molecule_id.is_unique:
        raise ValueError('Invalid parent rows')
    ids = set(frame.molecule_id)
    if set(query.molecule_id) != ids or set(ev.molecule_id.astype(str)) != ids:
        raise ValueError('Anchor, spectra and candidate evidence refer to different query IDs')
    if any(not s or len(s.split(';')) > 25 or not all(s.split(';')) for s in frame.smiles):
        raise ValueError('Invalid candidate list in parent')
    known = dict(ev[['smiles', 'metric_key']].dropna().itertuples(index=False, name=None))
    lib_max = ev.assign(molecule_id=ev.molecule_id.astype(str)).groupby('molecule_id').library_max.max()
    pairs, stats = scan_library(train, query, exclude_sources=['enveda-180', 'enveda-np-examples'], exclude_copies=True)
    answer, events = apply_policy(frame, pairs, lib_max.to_dict(), 'entropy_rank2', known)
    if not answer.molecule_id.equals(frame.molecule_id):
        raise RuntimeError('Reference overlay changed the query order')
    edits = {e['molecule_id']: e for e in events}
    for i, (mid, original) in enumerate(frame.itertuples(index=False, name=None)):
        before = original.split(';')
        after = answer.iloc[i].smiles.split(';')
        if mid in edits:
            old = edits[mid]['former_rank']
            if old >= 3:
                expected = [before[0], before[old - 1], *before[1:old - 1], *before[old:]]
            elif old == 0 and len(after) >= 2:
                expected = [before[0], after[1], *before[1:24]]
            else:
                raise ValueError('Reference overlay attempted to replace the head')
        else:
            expected = before
        if after != expected or len(after) > 25:
            raise ValueError('Reference overlay reordered an unrelated candidate')
    raw = anchor.read_bytes()
    if events:
        answer.to_csv(output, index=False)
        if not pd.read_csv(output, dtype=str, keep_default_na=False).equals(answer):
            raise ValueError('Output changed during CSV serialization')
    else:
        output.write_bytes(raw)
    receipt = dict(mode='entropy_rank2', molecules=len(frame), changed=len(events), search=stats,
                   rdkit=rdBase.rdkitVersion, anchor_sha256=hashlib.sha256(raw).hexdigest(),
                   output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), events=events)
    write_json(report, receipt)
    return receipt


def selfcheck(report):
    import pandas as pd
    import numpy as np
    from rdkit import rdBase
    from casmi.chemistry import metric_key_cached

    # Both scans support the third candidate. A small measured mass shift avoids a copied acquisition.
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        train, query, parent, features, output = [folder / x for x in ['train.parquet', 'test.parquet', 'parent.csv', 'features.parquet', 'result.csv']]
        original = ['CCO', 'CCC', 'CCN']
        pd.DataFrame([('q', ';'.join(original))], columns=['molecule_id', 'smiles']).to_csv(parent, index=False)
        ev = pd.DataFrame([('q', .2, s, metric_key_cached(s)) for s in original], columns=['molecule_id', 'library_max', 'smiles', 'metric_key'])
        ev.to_parquet(features, index=False)
        sample, reference = [], []
        for j, (a, p) in enumerate([('[M+H]+', 180.0), ('[M+Na]+', 201.982)]):
            mz = np.linspace(41 + j, 145 + j, 10)
            q = dict(molecule_id='q', spectrum_id=f's{j}', precursor_mz=p, adduct=a, ionization_mode='positive',
                     collision_energy_ev=[15.0 + j * 10], ms2_mzs=mz, ms2_normalized_intensities=np.linspace(.2, 1., 10))
            sample.append(q)
            reference.append(dict(q, ms2_mzs=mz + .006, ms2_normalized_intensities=np.linspace(.24, 1., 10),
                                  ingest_lib='test-library', instrument_type='qTOF', inchikey14=metric_key_cached('CCN'), normalized_smiles='CCN'))
        pd.DataFrame(sample).to_parquet(query, index=False)
        pd.DataFrame(reference).to_parquet(train, index=False)
        changed = apply(train, query, parent, features, output, folder / 'changed.json')
        if changed['changed'] != 1 or pd.read_csv(output).smiles.iloc[0] != 'CCO;CCN;CCC':
            raise RuntimeError('Synthetic promotion did not reach precisely rank 2')
        ev['library_max'] = .95
        ev.to_parquet(features, index=False)
        protected = apply(train, query, parent, features, output, folder / 'protected.json')
        if protected['changed'] or output.read_bytes() != parent.read_bytes():
            raise RuntimeError('Synthetic high-confidence control changed')
    write_json(report, dict(rank2_move=True, protected_bytes_identical=True, rdkit=rdBase.rdkitVersion))


def build(out):
    parent = ROOT / 'kaggle_apex495pub'
    meta = json.loads((parent / 'kernel-metadata.json').read_text(encoding='utf-8'))
    nb = json.loads((parent / meta['code_file']).read_text(encoding='utf-8'))
    verified = next((ROOT / 'anchor_control_results/trainret_scored_source/v1').glob('*.ipynb'))
    remote = json.loads(verified.read_text(encoding='utf-8'))['cells']
    cell_key = lambda c: (c['cell_type'], ''.join(c['source']))
    if [cell_key(c) for c in nb['cells']] != [cell_key(c) for c in remote[:len(nb['cells'])]]:
        raise RuntimeError('The 0.495 parent differs from the fetched notebook prefix')
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr('casmi/__init__.py', '')
        for name in ('casmi/chemistry.py', 'casmi/similarity.py', 'casmi/spectrum.py', 'casmi/reference_consensus.py',
                     'scripts/44_reference_backup_notebook.py'):
            bundle.write(ROOT / name, name)
    payload = archive.getvalue()
    src = f'''import base64, hashlib, io, json, os, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from rdkit import rdBase

assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
_ref_payload = base64.b64decode({base64.b64encode(payload).decode('ascii')!r})
assert hashlib.sha256(_ref_payload).hexdigest() == {hashlib.sha256(payload).hexdigest()!r}
with tempfile.TemporaryDirectory(dir=ROOT, prefix='backup-retrieval-') as _ref_dir:
    _ref_tmp = Path(_ref_dir)
    with zipfile.ZipFile(io.BytesIO(_ref_payload)) as _ref_zip:
        _ref_zip.extractall(_ref_tmp)
    _ref_driver = [sys.executable, str(_ref_tmp / 'scripts/44_reference_backup_notebook.py')]
    if not IS_RERUN:
        subprocess.run(_ref_driver + ['selfcheck', '--report', str(ROOT / 'reference_backup_selfcheck.json')], check=True)
    elif PIPELINE_DONE:
        _ref_answer = _ref_tmp / 'answer.csv'
        _ref_report = ROOT / 'reference_backup_receipt.json'
        _ref_remaining = 8.6 * 3600 - (time.time() - NB_T0)
        if _ref_remaining > 180:
            try:
                subprocess.run(_ref_driver + ['apply', '--train', str(COMP / 'train.parquet'), '--queries', str(COMP / 'test.parquet'),
                               '--anchor', str(ROOT / 'submission.csv'), '--evidence', str(ROOT / 'frozen_candidate_evidence.parquet'),
                               '--output', str(_ref_answer), '--report', str(_ref_report)], check=True, timeout=min(2400, _ref_remaining - 120))
                _ref_receipt = json.loads(_ref_report.read_text())
                assert _ref_receipt['molecules'] == len(SAMPLE_IDS)
                assert _ref_receipt['output_sha256'] == hashlib.sha256(_ref_answer.read_bytes()).hexdigest()
                os.replace(_ref_answer, ROOT / 'submission.csv')
                print('Reference rank-2 changes', _ref_receipt['changed'])
            except (subprocess.SubprocessError, OSError, AssertionError) as _ref_error:
                print('Reference backup retained its parent', repr(_ref_error))
                _ref_report.write_text(json.dumps(dict(applied=False, reason=repr(_ref_error))))
        else:
            _ref_report.write_text(json.dumps(dict(applied=False, reason='remaining session time')))
'''
    compile(src, 'reference-backup', 'exec')
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell.update(execution_count=None, outputs=[])
    nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                            id='reference-backup', source=src.splitlines(keepends=True)))
    meta.update(id='varianceofx/casmi26-entropy-reference-backup', title='CASMI26 Entropy Reference Backup',
                is_private=True, enable_internet=False)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / meta['code_file'], nb)
    write_json(out / 'kernel-metadata.json', meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    commands.add_parser('build').add_argument('--out', type=Path, required=True)
    commands.add_parser('selfcheck').add_argument('--report', type=Path, required=True)
    run = commands.add_parser('apply')
    for name in ('train', 'queries', 'anchor', 'evidence', 'output', 'report'):
        run.add_argument('--' + name, type=Path, required=True)
    arguments = vars(parser.parse_args())
    command = arguments.pop('cmd')
    {'build': build, 'selfcheck': selfcheck, 'apply': apply}[command](**arguments)


if __name__ == '__main__':
    main()
