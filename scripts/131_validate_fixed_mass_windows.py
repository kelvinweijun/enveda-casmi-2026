"""Transfer precursor mass rules to a separate fingerprint model and weak-match spectra."""
import argparse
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
from casmi.chemistry import neutral_mass
from casmi.fingerprint_agreement import condition_predictions
from casmi.precursor_likelihood import precursor_priority
from casmi.product_ion_mass import corrected_measurements
from casmi.pubchem_spectral_search import documentation_prior, search, shortlist
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'calibrated_pubchem_channel'
paired = import_module('106_validate_reference_margins').paired


def main(product=False):
    conf = DATA / 'pubchem_confirmation'
    cache = DATA / 'pubchem_mass_calibration'
    truth = pd.read_parquet(conf / 'truth.parquet').query("panel != 'MassBank'")
    anchors = json.loads((conf / 'rankings.json').read_bytes())
    q = pd.read_parquet(conf / 'queries.parquet')
    q = q.loc[q.molecule_id.isin(truth.index)].copy()
    q['target'] = neutral_mass(q.precursor_mz.to_numpy(), q.adduct.to_numpy())
    columns = {'fixed': 'target'}
    if product:
        weights = json.loads((DATA / 'product_ion_mass/model.json').read_bytes())
        for arm, decoy in [('product', False), ('decoy', True)]:
            columns[arm] = arm
            q[arm] = corrected_measurements(q, q.target, weights, decoy=decoy)
    targets = q.groupby('molecule_id')[list(columns.values())].median()
    missing = [mid for mid in truth.index if not (cache / (mid + '.npy')).exists()]
    prediction = condition_predictions(q.loc[q.molecule_id.isin(missing)],
                                       DATA / 'public_dec3/e112_code/model.pt') if missing else {}
    table = truth[['panel']].copy()
    for mid, row in truth.iterrows():
        candidates = pd.read_parquet(conf / 'windows' / (mid + '.parquet'))
        annotations = pd.read_parquet(conf / 'annotations' / (mid + '.parquet'))
        if len(annotations) != len(candidates):
            raise ValueError('Candidate and documentation rows disagree for ' + mid)
        path = cache / (mid + '.npy')
        baseline = anchors[mid]['observed_documented']
        ranks = {arm: baseline for arm in ('original', *columns)}
        if not candidates.empty and (path.exists() or mid in prediction):
            if path.exists():
                values = np.load(path, allow_pickle=False)
            else:
                _, channels = search(candidates.smiles.to_numpy(), {'query': prediction[mid]})
                values = channels['query']
            if len(values) != len(candidates):
                raise ValueError('Cached scores disagree with the window')
            valid = np.isfinite(values)
            if valid.any():
                scores = (values - np.median(values[valid])) / max(.5, values[valid].std()) + documentation_prior(annotations)
                orders = {arm: precursor_priority(scores, targets.at[mid, col], candidates.mass)
                          for arm, col in columns.items()}
                for arm, score in [('original', scores), *orders.items()]:
                    ranks[arm] = [s for s, _, _ in shortlist(candidates.smiles.to_numpy(), score, 25)]
                if ranks['original'] != baseline:
                    raise ValueError('Frozen spectrum-based rankings disagree for ' + mid)
        for arm, predictions in ranks.items():
            table.at[mid, arm] = scored_rank(predictions, row.answer)
    OUT.mkdir(parents=True, exist_ok=True)
    title = 'product_windows' if product else 'independent_windows'
    table.to_parquet(OUT / (title + '.parquet'))
    groups = [('combined', table), *table.groupby('panel')]
    if product:
        report = {name: {arm: paired(g.fixed, g[arm]) for arm in ('product', 'decoy')} for name, g in groups}
    else:
        report = {name: paired(g.original, g.fixed) for name, g in groups}
    (OUT / (title + '.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    for name, r in report.items():
        if product:
            r = r['product']
        print(name, r['n'], round(r['delta'], 5), r['wins'], r['losses'], flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product-ions', action='store_true')
    main(parser.parse_args().product_ions)
