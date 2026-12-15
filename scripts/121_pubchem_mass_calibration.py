"""Apply a batch-calibrated mass likelihood to the complete PubChem search before truncation."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fingerprint_agreement import condition_predictions
from casmi.mass_calibration import mass_evidence
from casmi.pubchem_spectral_search import documentation_prior, search, shortlist
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
CONFIRM = DATA / 'pubchem_confirmation'
OUT = DATA / 'pubchem_mass_calibration'
paired = import_module('106_validate_reference_margins').paired


def calibration():
    frames = []
    for name in ('archive', 'development', 'independent', 'MassBank'):
        frame = pd.read_parquet(DATA / 'mass_calibration' / (name + '_errors.parquet'),
                                columns=['molecule_id', 'adduct', 'precursor_mz', 'offset', 'scale', 'references'])
        if name != 'MassBank':
            frame['molecule_id'] = name + '_' + frame.molecule_id
        frames.append(frame)
    all_scans = pd.concat(frames, ignore_index=True)
    return {m: rows for m, rows in all_scans.loc[all_scans.references.gt(0)].groupby('molecule_id')}


def rank():
    q = pd.read_parquet(CONFIRM / 'queries.parquet')
    previous = json.loads((CONFIRM / 'rankings.json').read_bytes())
    calibrants = calibration()
    frozen = {m: {a: previous[m]['observed_documented'] for a in ('original', 'raw', 'calibrated')} for m in q.molecule_id.unique()}
    projected = condition_predictions(q, DATA / 'public_dec3/e112_code/model.pt')
    tested = []
    for mid in sorted(set(frozen) & set(calibrants) & set(projected)):
        candidates = pd.read_parquet(CONFIRM / 'windows' / (mid + '.parquet'))
        if candidates.empty:
            continue
        annotations = pd.read_parquet(CONFIRM / 'annotations' / (mid + '.parquet'))
        if len(annotations) != len(candidates):
            raise ValueError('Candidate and annotation records differ')
        scores_file = OUT / (mid + '.npy')
        if scores_file.is_file():
            raw_score = np.load(scores_file, allow_pickle=False)
        else:
            _, channels = search(candidates.smiles.to_numpy(), {'query': projected[mid]})
            raw_score = channels['query']
            with scores_file.with_suffix('.partial').open('wb') as stream:
                np.save(stream, raw_score, allow_pickle=False)
            scores_file.with_suffix('.partial').replace(scores_file)
        if raw_score.shape != (len(candidates),):
            raise ValueError('Stored query scores are not aligned')
        ok = np.isfinite(raw_score)
        if not ok.any():
            continue
        scores = (raw_score - np.median(raw_score[ok])) / max(.5, raw_score[ok].std()) + documentation_prior(annotations)
        smiles = candidates.smiles.to_numpy()
        original = [s for s, _, _ in shortlist(smiles, scores, 25)]
        if original != frozen[mid]['original']:
            raise ValueError('The published parent search did not reproduce for ' + mid)
        raw, corrected = mass_evidence(candidates.mass.to_numpy(), calibrants[mid])
        for name, evidence in [('raw', raw), ('calibrated', corrected)]:
            frozen[mid][name] = [s for s, _, _ in shortlist(smiles, scores + .40 * evidence.mean(axis=0), 25)]
        tested.append(mid)
        if len(tested) % 10 == 0:
            print(len(tested), 'calibrated windows', flush=True)
    (OUT / 'rankings.json').write_text(json.dumps(frozen) + '\n', encoding='utf8')
    return frozen, set(tested)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rankings, tested = rank()
    truth = pd.read_parquet(CONFIRM / 'truth.parquet')
    if set(rankings) != set(truth.index):
        raise ValueError('Incomplete frozen window rankings')
    table = truth[['panel']].copy()
    for arm in ('original', 'raw', 'calibrated'):
        table[arm] = [scored_rank(rankings[mid][arm], s) for mid, s in truth.answer.items()]
    table['qualified'] = table.index.isin(tested)
    report = {}
    for name, group in [('competition_weak_positive', table.loc[table.panel.ne('MassBank')]), *table.groupby('panel')]:
        arms = {a: paired(group.original, group[a]) for a in ('raw', 'calibrated')}
        arms['calibrated_vs_raw'] = paired(group.raw, group.calibrated)
        report[name] = dict(qualified=int(group.qualified.sum()), outcomes=arms)
        print(name, report[name]['qualified'], {a: (round(v['delta'], 5), v['wins'], v['losses'], v['top25'])
              for a, v in arms.items()}, flush=True)
    table.to_parquet(OUT / 'ranks.parquet')
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
