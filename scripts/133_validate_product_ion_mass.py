"""Fit mass reconstruction on native training scans, then test its mass error on held-out identities."""
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.mass_calibration import candidate_mass
from casmi.product_ion_mass import SHIFTS, fit_blend, product_evidence

DATA = ROOT / 'analog_research'
OUT = DATA / 'product_ion_mass'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
MEASURE = ['adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']


def features(keys, scans, expected):
    result = []
    for mid, row, exact in zip(keys, scans, expected, strict=True):
        adduct, precursor, mz, intensity = row
        if adduct not in SHIFTS or not np.isfinite(exact):
            continue
        original = precursor - SHIFTS[adduct]
        if not np.isfinite(original) or original <= 0.:
            continue
        real, n, parent = product_evidence(*row)
        decoy, false_n, false_parent = product_evidence(*row, decoy=True)
        result.append(dict(molecule_id=mid, adduct=adduct, mass=original, expected=exact,
                           target=(exact / original - 1.) * 1.e6, parent=real[0], losses=real[1],
                           decoy_parent=decoy[0], decoy_losses=decoy[1], found=n,
                           precursor_peak=parent, decoy_found=false_n, decoy_peak=false_parent))
    return result


def extract_training():
    rows = pd.read_parquet(DATA / 'structural_properties/fit_rows.parquet')
    rows = rows.loc[rows.source.eq('native')].sort_index()
    if len(rows) != 20000 or not rows.index.is_unique:
        raise ValueError('Unexpected native training identity inventory')
    positions = rows.index.to_numpy()
    selected = rows.assign(exact=rows.smiles.map(candidate_mass))
    offset = 0
    result = []
    for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=8192, columns=['ingest_lib', 'inchikey14', *MEASURE],
                                                    use_threads=False):
        left, right = np.searchsorted(positions, [offset, offset + len(batch)])
        if right > left:
            meta = selected.iloc[left:right]
            picked = batch.take(pa.array(positions[left:right] - offset)).to_pylist()
            if any(r['ingest_lib'] != 'enveda-180' or r['inchikey14'] != key or r['adduct'] != mode
                   for r, key, mode in zip(picked, meta.inchikey14, meta.adduct, strict=True)):
                raise ValueError('Wrong source, structure or polarity at selected spectrum offset')
            result.extend(features(meta.identity_group, [[r[k] for k in MEASURE] for r in picked], meta.exact))
        offset += len(batch)
    return pd.DataFrame(result)


def identity_fold(mid):
    return int.from_bytes(hashlib.sha256(str(mid).encode()).digest()[:4], 'little') % 5


def infer(data, weights):
    d = data.copy()
    d['corrected_mass'] = d.mass
    d['decoy_mass'] = d.mass
    for adduct, model in weights.items():
        take = d.adduct.eq(adduct)
        for name, cols in [('corrected_mass', ['parent', 'losses']), ('decoy_mass', ['decoy_parent', 'decoy_losses'])]:
            ppm = d.loc[take, cols].to_numpy() @ model
            d.loc[take, name] = d.loc[take, 'mass'].to_numpy() * (1. + 1.e-6 * ppm)
    return d


def metrics(d):
    grouped = d.groupby('molecule_id').agg(mass=('mass','median'), corrected_mass=('corrected_mass','median'),
                                          decoy_mass=('decoy_mass','median'), expected=('expected','first'))
    errors = {arm: ((grouped[arm] / grouped.expected - 1.) * 1.e6).abs()
              for arm in ('mass','corrected_mass','decoy_mass')}
    change = errors['corrected_mass'] - errors['mass']
    return dict(queries=len(grouped), spectra=len(d), with_parent=int(d.precursor_peak.sum()),
                with_loss=int(d.found.gt(0).sum()), with_decoy_parent=int(d.decoy_peak.sum()),
                with_decoy_loss=int(d.decoy_found.gt(0).sum()),
                median_abs_ppm={arm: float(v.median()) for arm,v in errors.items()},
                mean_capped_abs_ppm={arm: float(v.clip(upper=15.).mean()) for arm,v in errors.items()},
                improved_half_ppm=int(change.lt(-.5).sum()), worsened_half_ppm=int(change.gt(.5).sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cached = OUT / 'training_features.parquet'
    if not cached.exists():
        data = extract_training()
        data.to_parquet(cached)
    else:
        data = pd.read_parquet(cached)
    fit = data.molecule_id.map(identity_fold).ne(0) & data.target.abs().le(20.)
    weights = {adduct: fit_blend(d[['parent','losses']], d.target) for adduct,d in data.loc[fit].groupby('adduct')}
    models = {k: v.tolist() for k,v in weights.items()}
    (OUT / 'model.json').write_text(json.dumps(models, indent=2) + '\n', encoding='utf8')
    report = dict(training_scans=int(fit.sum()), weights=models, outcomes={})
    check = data.loc[data.molecule_id.map(identity_fold).eq(0)]
    for name, d in check.groupby('adduct'):
        report['outcomes']['validation_' + name] = metrics(infer(d, weights))
    print('training', report['training_scans'], models, flush=True)
    panels = import_module('122_validate_conjugate_retrieval').panels
    full = []
    for native in (False, True):
        queries, truth = panels(native)
        ref = truth.normalized_smiles.map(candidate_mass)
        for name, group in truth.groupby('panel'):
            q = queries.loc[queries.molecule_id.isin(group.index)]
            d = pd.DataFrame(features(q.molecule_id, q[MEASURE].itertuples(index=False, name=None), q.molecule_id.map(ref)))
            if d.empty:
                continue
            d = infer(d, weights)
            full.append(d.assign(panel=name))
            r = metrics(d)
            report['outcomes'][name] = r
            print(name, r['queries'], r['with_loss'], {k: round(v,3) for k,v in r['median_abs_ppm'].items()},
                  r['improved_half_ppm'], r['worsened_half_ppm'], flush=True)
    pd.concat(full, ignore_index=True).to_parquet(OUT / 'measurements.parquet')
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
