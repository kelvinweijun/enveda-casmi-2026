"""Fit compact property regressors on identity-purged native and cross-instrument spectra."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import index_spectra
from casmi.structural_properties import ADDUCT, PROPERTIES, describe, fit

DATA = ROOT / 'analog_research'
OUT = DATA / 'structural_properties'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
IDS = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'


def select():
    keys = import_module('114_fit_diagnostic_fingerprints').holdout()
    seen = pd.read_parquet(IDS, columns=['smiles', 'scorer_key', 'identity_group', 'inchikey14'])
    blocked = set(seen.loc[seen.inchikey14.isin(keys) | seen.scorer_key.isin(keys), 'identity_group'])
    samples = []
    for source, directory in [('library', 'diagnostic_fingerprints'), ('native', 'native_fingerprints')]:
        frame = pd.read_parquet(DATA / directory / 'fitted_identities.parquet')
        if set(frame.identity_group) & blocked:
            raise ValueError('A held-out identity entered the property fit')
        frame = frame.groupby('adduct', group_keys=False, observed=True).sample(n=10000, random_state=261210)
        samples.append(frame.assign(source=source))
    target = pd.concat(samples, ignore_index=True)
    structures = seen[['inchikey14', 'smiles']].drop_duplicates('inchikey14')
    target = target.merge(structures, on='inchikey14', validate='many_to_one')
    target = target.set_index(['inchikey14', 'adduct', 'source'])
    targets = pa.array(sorted(set(target.index.get_level_values(0))))
    chosen = {}
    offset = 0
    columns = ['inchikey14', 'adduct', 'ingest_lib', 'num_peaks']
    for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=65536, columns=columns):
        indices = pc.indices_nonzero(pc.is_in(batch['inchikey14'], value_set=targets))
        for pos, row in zip(indices.to_pylist(), batch.take(indices).to_pylist()):
            if row['ingest_lib'] == 'enveda-np-examples' or row['num_peaks'] is None or row['num_peaks'] < 4:
                continue
            source = 'native' if row['ingest_lib'] == 'enveda-180' else 'library'
            key = row['inchikey14'], row['adduct'], source
            # The strongest informative scan of a structure, with a slight preference for uncluttered spectra.
            quality = min(row['num_peaks'], 64) - .015 * abs(row['num_peaks'] - 64)
            if key in target.index and (key not in chosen or quality > chosen[key][0]):
                chosen[key] = quality, offset + pos
        offset += len(batch)
    use = target.loc[list(chosen)].copy()
    use['row'] = [chosen[ix][1] for ix in use.index]
    use = use.reset_index().set_index('row').sort_index()
    usable = [describe(s) is not None for s in use.smiles]
    return use.loc[usable], len(blocked)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, blocked = select()
    rows.to_parquet(OUT / 'fit_rows.parquet')
    print('Eligible spectra', len(rows), 'excluded identity groups', blocked, flush=True)
    bank = index_spectra(TRAIN, rows)
    rng = np.random.default_rng(261210)
    ids = np.sort(rows.identity_group.unique())
    eval_groups = set(rng.permutation(ids)[:max(1, len(ids) // 10)])
    report = dict(excluded_groups=blocked, sampled=len(rows), evaluation_groups=len(eval_groups), models={})
    for label, adduct in ADDUCT.items():
        mask = rows.adduct.eq(adduct).to_numpy()
        sub = rows.loc[mask]
        desc = [describe(s) for s in sub.smiles]
        features = np.stack([x[0] for x in desc])
        values = np.stack([x[1] for x in desc])
        train = ~sub.identity_group.isin(eval_groups).to_numpy()
        model, predicted, target = fit(bank[mask], features, values, train)
        np.savez_compressed(OUT / (label + '.npz'), **model)
        # Invert whitening to report prediction error in the original physical properties.
        measured = (values - features @ model['formula_coef'])[~train]
        residual_prediction = predicted[~train] @ np.linalg.inv(model['transform'])
        table = {}
        for source in ('native', 'library'):
            selected = sub.source.to_numpy()[~train] == source
            mse = np.mean((measured[selected] - residual_prediction[selected]) ** 2, axis=0)
            null_mse = np.mean(measured[selected] ** 2, axis=0)
            table[source] = dict(n=int(selected.sum()), fractional_error_reduction=dict(zip(
                PROPERTIES, (1. - mse / np.maximum(null_mse, 1.e-8)).tolist())))
        report['models'][label] = dict(training=int(train.sum()), validation=int((~train).sum()),
                                      bins=len(model['bins']), metrics=table)
        print(label, {s: round(np.mean(list(v['fractional_error_reduction'].values())), 4)
                      for s, v in table.items()}, flush=True)
    (OUT / 'fit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=3):
        main()
