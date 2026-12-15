"""Test whether matched unrelated spectra can identify and remove fingerprint-model background."""

import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fingerprint_agreement import condition_predictions
from casmi.pubchem_spectral_search import documentation_prior, search, shortlist
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'spectral_background'
WEIGHTS = {'raw': 0., 'half': .5, 'residual': 1.}
paired = import_module('106_validate_reference_margins').paired


def background(query, project):
    meta = query.groupby('molecule_id').agg(
        mass=('precursor_mz', 'median'), adduct=('adduct', lambda x: tuple(sorted(set(x)))),
        mode=('ionization_mode', lambda x: tuple(sorted(set(x)))),
        instrument=('instrument_type', lambda x: tuple(sorted(set(x.dropna())))))
    mean = {k: v.mean(axis=0) for k, v in project.items()}
    result = {}
    for mid in project:
        here = meta.loc[mid]
        others = [(key, row) for key, row in meta.iterrows()
                  if key != mid and key in project and row['mode'] == here['mode']]
        others.sort(key=lambda x: (x[1]['adduct'] != here['adduct'], x[1]['instrument'] != here['instrument'],
                                   abs(np.log(x[1]['mass'] / here['mass'])), x[0]))
        keys = [key for key, _ in others[:12]]
        if len(keys) >= 6:
            result[mid] = (np.stack([mean[key] for key in keys]).mean(axis=0, keepdims=True), keys)
    return result


def cohorts():
    ext = DATA / 'external_structure_benchmark'
    conf = DATA / 'pubchem_confirmation'
    gnps = pd.read_parquet(ext / 'truth.parquet')[['normalized_smiles']].rename(columns={'normalized_smiles': 'answer'})
    conf_truth = pd.read_parquet(conf / 'truth.parquet')
    previous = json.loads((conf / 'rankings.json').read_bytes())
    ext_rank = json.loads((DATA / 'full_pubchem/documented/rankings.json').read_bytes())
    yield ('GNPS', pd.read_parquet(ext / 'queries.parquet'), gnps, DATA / 'full_pubchem/external',
           DATA / 'full_pubchem/external_annotations', {m: ext_rank[m]['observed_search'] for m in gnps.index})
    query = pd.read_parquet(conf / 'queries.parquet')
    for name, truth in conf_truth.groupby('panel', sort=False):
        yield (name, query.loc[query.molecule_id.isin(truth.index)], truth, conf / 'windows', conf / 'annotations',
               {m: previous[m]['observed_documented'] for m in truth.index})


def rank(name, query, windows, annotations, original):
    projected = condition_predictions(query, DATA / 'public_dec3/e112_code/model.pt')
    nulls = background(query, projected)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for mid in sorted(original):
        dest = out / (mid + '.json')
        if dest.is_file():
            results[mid] = json.loads(dest.read_bytes())
            continue
        arms = {arm: original[mid] for arm in WEIGHTS}
        arms['background_only'] = []
        donors = []
        if mid in nulls:
            bp, donors = nulls[mid]
            pool = pd.read_parquet(windows / (mid + '.parquet')).smiles.to_numpy()
            ann = pd.read_parquet(annotations / (mid + '.parquet'))
            if len(ann) != len(pool):
                raise ValueError('PubChem window and annotations differ for ' + mid)
            _, channels = search(pool, {'observed': projected[mid], 'background': bp})
            valid = np.isfinite(channels['observed']) & np.isfinite(channels['background'])
            prior = documentation_prior(ann)
            if valid.any():
                for arm in arms:
                    values = np.full(len(pool), -np.inf)
                    obs, null = channels['observed'][valid], channels['background'][valid]
                    signal = null if arm == 'background_only' else obs - WEIGHTS[arm] * null
                    values[valid] = (signal - np.median(signal)) / max(.5, signal.std()) + prior[valid]
                    arms[arm] = [s for s, _, _ in shortlist(pool, values, 25)]
                if arms['raw'] != original[mid]:
                    raise ValueError('The unadjusted search did not reproduce for ' + mid)
        results[mid] = dict(donors=donors, ranks=arms)
        temp = dest.with_suffix('.partial')
        temp.write_text(json.dumps(results[mid]), encoding='utf8')
        temp.replace(dest)
        if len(results) % 12 == 0:
            print(name, len(results), 'windows complete', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=('GNPS', 'MassBank', 'archive', 'development', 'independent'))
    args = parser.parse_args()
    for name, query, truth, windows, annotations, original in cohorts():
        if args.panel and name != args.panel:
            continue
        ranks = rank(name, query, windows, annotations, original)
        table = pd.DataFrame(index=truth.index)
        for arm in (*WEIGHTS, 'background_only'):
            table[arm] = [scored_rank(ranks[m]['ranks'][arm], s) for m, s in truth.answer.items()]
        eligible = np.asarray([bool(ranks[m]['donors']) for m in table.index])
        report = {arm: paired(table.raw, table[arm]) for arm in WEIGHTS}
        if eligible.any():
            report['background_only'] = paired(table.loc[eligible, 'raw'], table.loc[eligible, 'background_only'])
        report['eligible'] = int(eligible.sum())
        table.to_parquet(OUT / (name + '_ranks.parquet'))
        (OUT / (name + '_report.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
        print(name, report['eligible'], {a: (round(report[a]['delta'], 5), report[a]['wins'], report[a]['losses'])
                                         for a in WEIGHTS}, flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
