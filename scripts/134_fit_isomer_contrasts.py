"""Train and evaluate spectrum–structure contrasts on distinct formulas and measured isomer pairs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import index_spectra
from casmi.isomer_contrasts import GENERATORS, canonical_axes, feature_bins, margins, pairs, representation
from casmi.structural_properties import ADDUCT, spectral_matrix

DATA = ROOT / 'analog_research'
OUT = DATA / 'isomer_contrasts'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
IDENTITIES = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'


def inventory():
    selected = pd.read_parquet(DATA / 'structural_properties/fit_rows.parquet').sort_index()
    pos = selected.index.to_numpy()
    rows = []
    start = 0
    columns = ['ingest_lib','inchikey14','molecular_formula','instrument_type','collision_energy_ev']
    for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=65536, columns=columns, use_threads=False):
        lo, hi = np.searchsorted(pos, [start, start + len(batch)])
        if hi > lo:
            for rec in batch.take(pos[lo:hi] - start).to_pylist():
                energies = np.atleast_1d(np.asarray(rec['collision_energy_ev'],dtype=float))
                energies = energies[np.isfinite(energies)]
                rows.append((rec['inchikey14'], rec['ingest_lib'], rec['molecular_formula'],
                             str(rec['instrument_type'] or 'unknown'), np.median(energies) if len(energies) else np.nan))
        start += len(batch)
    meta = pd.DataFrame(rows, columns=['key','collection','formula','instrument','energy'], index=pos)
    if not np.array_equal(meta.key, selected.inchikey14):
        raise ValueError('Reference spectrum index did not match training identities')
    selected = selected.join(meta.drop(columns='key')).rename(columns={'identity_group':'group'})
    keep = (selected.formula.notna() & selected.formula.ne('') &
            ~selected.collection.str.contains('nist', case=False, na=False) &
            selected.collection.ne('enveda-np-examples'))
    return selected.loc[keep].copy()


def fold(formula):
    return int.from_bytes(hashlib.sha256(formula.encode()).digest()[:4], 'little') % 8


def accuracy(margins):
    return float((np.sum(margins > 0.) + .5 * np.sum(margins == 0.)) / len(margins)) if len(margins) else None


def assess(actual, assignment, threshold):
    confident = np.abs(actual) >= threshold
    return dict(pairs=len(assignment), queries=len(actual), single_query=accuracy(actual),
                two_spectrum_assignment=accuracy(assignment), confident=int(confident.sum()),
                confident_accuracy=accuracy(actual[confident]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = inventory()
    table = pq.read_table(IDENTITIES, columns=['inchikey14', 'identity_group', 'scorer_key']).to_pandas()
    from importlib import import_module
    excluded = import_module('114_fit_diagnostic_fingerprints').holdout()
    blocked = set(table.loc[table.inchikey14.isin(excluded) | table.scorer_key.isin(excluded),'identity_group'])
    if set(meta.group) & blocked:
        raise ValueError('Previous evaluation identities entered model fitting')
    del table
    bank = index_spectra(TRAIN, meta)
    report = {}
    for mode, adduct in ADDUCT.items():
        choose = meta.adduct.eq(adduct).to_numpy()
        data = meta.loc[choose].reset_index(drop=True)
        spectra = bank[choose]
        family_fold = data.formula.map(fold).to_numpy()
        pair = pairs(data)
        if not np.array_equal(family_fold[pair[:,0]], family_fold[pair[:,1]]):
            raise ValueError('A pair crosses formula groups')
        train, cal, test = (pair[subset] for subset in
                            (family_fold[pair[:,0]] >= 2, family_fold[pair[:,0]] == 1, family_fold[pair[:,0]] == 0))
        bins = feature_bins(spectra, np.unique(train))
        X = spectral_matrix(spectra,bins)
        for kind in GENERATORS:
            representation.cache_clear()
            Y = np.stack([representation(s,kind) for s in data.smiles])
            model = canonical_axes(X, Y, train)
            model['bins'] = bins
            projected = X @ model['spectral_axis'] - model['spectral_center'] @ model['spectral_axis']
            chem = Y @ model['structural_axis']
            cm, _ = margins(projected,chem,cal)
            # Temperature converts a unit of model evidence to log odds on calibration formulas.
            from scipy.optimize import minimize_scalar
            temp = minimize_scalar(lambda t: np.logaddexp(0., -t * cm).mean(), bounds=(0., 20. / max(np.std(cm),1.e-9)),
                                   method='bounded').x
            cutoff = float(np.quantile(np.abs(cm), .9))
            model.update(temperature=np.float64(temp), confidence=np.float64(cutoff))
            key = mode + '_' + kind
            result = dict(training_pairs=len(train), calibration_pairs=len(cal), evaluation_formulas=int(data.formula.iloc[test[:,0]].nunique()),
                          temperature=float(temp), threshold=cutoff)
            for group, keep in [('all',np.ones(len(test),bool)),
                                ('native', data.source.to_numpy()[test[:,0]] == 'native'),
                                ('library', data.source.to_numpy()[test[:,0]] == 'library')]:
                m, assignment = margins(projected,chem,test[keep])
                result[group] = assess(m,assignment,cutoff)
            report[key] = result
            np.savez_compressed(OUT / (key + '.npz'), **model)
            print(key, len(train), len(test), result['all'], flush=True)
    (OUT / 'fit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=3):
        main()
