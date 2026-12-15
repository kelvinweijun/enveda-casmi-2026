"""Package the independently validated precursor correction on a scored parent."""
import argparse
import hashlib
import json
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from textwrap import indent

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import PROTON
from casmi.scoring_identity import guess_slots, scored_rank

builder = import_module('110_build_frontier_pair')
FOLDER = ROOT / 'kaggle_mass_calibration'
TITLE = 'CASMI26 Batch Precursor Mass Calibration'
SLUG = 'casmi26-batch-precursor-mass-calibration'


def inference_cell():
    path = ROOT / 'casmi/mass_calibration.py'
    source = path.read_text(encoding='utf8')
    dependency = 'from .chemistry import PROTON'
    if source.count(dependency) != 1:
        raise ValueError('Mass calibration dependency changed')
    source = source.replace(dependency, 'PROTON = ' + repr(PROTON))
    return '''def apply_batch_mass_calibration(working_dir, competition_dir, official, complete):
    import json
    from pathlib import Path
    import pandas as pd
''' + indent(source, '    ') + '''
    target = Path(working_dir) / 'submission.csv'
    table = pd.read_csv(target, dtype=str, keep_default_na=False)
    if list(table) != ['molecule_id', 'smiles'] or not table.molecule_id.is_unique:
        raise ValueError('Unexpected parent submission format')
    query = pd.read_parquet(Path(competition_dir) / 'test.parquet',
                            columns=['molecule_id','instrument_type','adduct','precursor_mz'])
    query['molecule_id'] = query.molecule_id.astype(str)
    if set(query.molecule_id) != set(table.molecule_id):
        raise ValueError('Parent predictions and spectra have different molecule IDs')
    original = table.set_index('molecule_id').smiles.map(lambda v: [s.strip() for s in v.split(';') if s.strip()]).to_dict()
    if official and (not complete or not all(original.values())):
        raise ValueError('The upstream competition predictions are incomplete')
    calibration = fit_calibration(query, original)
    adjusted = calibrated_ranks(original, calibration)['adjusted']
    if any(len(order) > 25 or order[:1] != original[mid][:1] or sorted(order) != sorted(original[mid])
           for mid, order in adjusted.items()):
        raise ValueError('Calibration changed the original candidate set or first guess')
    changed = sum(order != original[mid] for mid, order in adjusted.items())
    if changed:
        table['smiles'] = table.molecule_id.map(lambda mid: ';'.join(adjusted[mid]))
        temp = target.with_suffix('.mass_calibration_tmp')
        table.to_csv(temp, index=False)
        temp.replace(target)
    audit = dict(molecules=len(original), eligible=calibration.loc[calibration.references.gt(0),'molecule_id'].nunique(),
                 changed_lists=changed, changed_first=0, official=bool(official))
    audit['eligible'] = int(audit['eligible'])
    (Path(working_dir) / 'mass_calibration_audit.json').write_text(json.dumps(audit, indent=2) + '\\n', encoding='utf8')
    print(audit, flush=True)

apply_batch_mass_calibration(ROOT, COMP, bool(globals().get('IS_RERUN')), bool(globals().get('PIPELINE_DONE', True)))
'''


def build(parent='524'):
    name, title, folder = SLUG, TITLE, FOLDER
    metadata = ROOT / 'kaggle_frontier_control/kernel-metadata.json'
    source_path, expected_digest = builder.PARENT / 'notebook.ipynb', builder.PARENT_SHA
    credit = 'Omer Faruk Merey’s published 0.524 version 2'
    link = 'https://www.kaggle.com/code/omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps'
    if parent == '531':
        metadata = ROOT / 'kaggle_sanpier531_final/kernel-metadata.json'
        source_path = metadata.parent / json.loads(metadata.read_bytes())['code_file']
        expected_digest = '266918c6cc6284dadb3c9c4c7dc36ff913508ca76e2efc615a132f3aef06d5e9'
        credit = 'the team’s 0.531 reproduction of Sanpier’s neural rank-one swap'
        link = 'https://www.kaggle.com/code/varianceofx/casmi26-sanpier531-final'
        name, title = 'casmi26-calibrated-precursors-531', 'CASMI26 Calibrated Precursors 531'
        folder = ROOT / 'kaggle_calibrated_precursors_531'
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != expected_digest:
        raise ValueError('Unrecognized parent notebook')
    nb = json.loads(source_path.read_bytes())
    frozen = [''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code']
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    nb['cells'].insert(0, dict(cell_type='markdown', id='calibration-credit', metadata={}, source=[
        '# Batch precursor calibration\n',
        f'This entry uses {credit} and retains its upstream credits. '
        'The final cell estimates the mass error per instrument and ion mode from other molecules in the batch. '
        'It reorders guesses 2–12 while holding the first choice and the complete candidate list fixed. '
        f'[{"Public parent" if parent == "524" else "Scored parent"}]({link})']))
    cell = inference_cell()
    compile(cell, 'mass_calibration_entry', 'exec')
    nb['cells'].append(dict(cell_type='code', id='mass-calibration', metadata={}, execution_count=None, outputs=[],
                            source=cell.splitlines(keepends=True)))
    if frozen != [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][:-1]:
        raise ValueError('Parent executable source changed')
    raw = json.dumps(nb, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    if len(raw) >= 1048576:
        raise ValueError('Entry exceeds the notebook source-size limit')
    meta = json.loads(metadata.read_bytes())
    meta.update(id='varianceofx/' + name, title=title, code_file='notebook.ipynb')
    folder.mkdir(exist_ok=True)
    (folder / 'notebook.ipynb').write_bytes(raw)
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8')
    print(name, len(frozen), 'upstream executable cells;', len(raw), 'bytes', flush=True)
    return cell


def replay(cell):
    bench = import_module('118_validate_mass_calibration')
    name, query, anchor, truth = next(x for x in bench.panels() if x[0] == 'development')
    expected = pd.read_parquet(bench.OUT / (name + '_ranks.parquet'))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        query.to_parquet(folder / 'test.parquet', index=False)
        pd.DataFrame([(k, ';'.join(v)) for k, v in anchor.items()], columns=['molecule_id', 'smiles']).to_csv(folder / 'submission.csv', index=False)
        exec(compile(cell, 'packaged_replay', 'exec'), {'ROOT': folder, 'COMP': folder, 'IS_RERUN': True, 'PIPELINE_DONE': True})
        orders = pd.read_csv(folder / 'submission.csv', dtype=str).set_index('molecule_id').smiles.map(guess_slots)
        ranks = pd.Series({m: scored_rank(orders.at[m], s) for m, s in truth.items()})
        if not ranks.eq(expected.adjusted).all() or set(ranks.index) != set(expected.index):
            raise ValueError('Packaged calibration failed to reproduce its frozen ranks')
        receipt = dict(json.loads((folder / 'mass_calibration_audit.json').read_bytes()), verified_ranks=len(ranks))
        (bench.OUT / 'packaged_replay.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
        print('Exact packaged rank parity', len(ranks), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--parent', choices=('524', '531'), default='524')
    cli.add_argument('--check', action='store_true', help='Replay the packaged final cell on the development cohort')
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    scoring_cell = build(args.parent)
    if args.check:
        replay(scoring_cell)
