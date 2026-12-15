"""Evaluate candidate retrieval on experimental spectra of structures outside competition training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.catalogue_evidence import run
from casmi.chemistry import neutral_mass
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT/'analog_research'
TRAIN = ROOT/'tools/_compdl/train.parquet'
IDENTITIES = ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
GNPS = DATA/'gnps_reference/gnps_cc0_trainschema.parquet'
OUT = DATA/'external_structure_benchmark'


def make_panel(limit):
    blocked = pd.read_parquet(IDENTITIES, columns=['inchikey14','scorer_key'])
    # Some aliases use a different raw SMILES but are equivalent under the competition metric.
    raw_keys = set(pd.read_parquet(TRAIN, columns=['inchikey14']).inchikey14.dropna())
    training = raw_keys | set(blocked.scorer_key.dropna()) | set(blocked.inchikey14.dropna())
    cols = ['inchikey14','normalized_smiles','library','adduct','precursor_mz','instrument_type','spectrum_id']
    meta = pd.read_parquet(GNPS, columns=cols)
    meta = meta.loc[~meta.inchikey14.isin(training) & meta.inchikey14.notna() & meta.normalized_smiles.notna()
                    & meta.precursor_mz.between(150,950) & meta.adduct.isin(['[M+H]+','[M-H]-'])].copy()
    meta['stratum'] = np.select(
        [meta.library.str.contains('NATURALPRODUCT|NATURAL-PRODUCT|LICHEN', na=False),
         meta.library.str.startswith('MSNLIB',na=False)],
        ['natural-product collections','MSnLib'], default='other libraries')
    meta['identity'] = meta.normalized_smiles.map({s:connectivity(s) for s in meta.normalized_smiles.unique()})
    meta = meta.loc[meta.identity.notna() & ~meta.identity.isin(training)].copy()
    masses = {s:CalcExactMolWt(Chem.MolFromSmiles(s)) for s in meta.normalized_smiles.unique()}
    neutral = neutral_mass(meta.precursor_mz.to_numpy(), meta.adduct.to_numpy())
    exact = meta.normalized_smiles.map(masses)
    meta = meta.loc[np.abs(neutral-exact) <= np.maximum(.004,exact*15e-6)]
    # Sample independently of candidate availability, measured similarities and predictions.
    priority = {k:i for i,k in enumerate(['natural-product collections','MSnLib','other libraries'])}
    families = meta.assign(priority=meta.stratum.map(priority)).sort_values(['priority','spectrum_id']).drop_duplicates('identity')
    candidates = families.sort_values('identity').sample(frac=1, random_state=261204)
    # Check peak quality before selecting the final number, so one bad measurement needn't discard its entire source.
    probe = candidates.groupby('stratum', sort=False).head(4*limit)
    meta = meta.merge(probe[['identity','stratum']], on=['identity','stratum'])
    scan_ids = meta.spectrum_id.unique().tolist()
    full = pd.read_parquet(GNPS, filters=[('spectrum_id','in',scan_ids)])
    full = full.merge(meta[['spectrum_id','identity','stratum']].drop_duplicates(),on='spectrum_id',validate='many_to_one')
    full['usable'] = [int(np.count_nonzero((np.asarray(m)<p-.5) & (np.asarray(j)>0)))
                      for m,j,p in zip(full.ms2_mzs,full.ms2_normalized_intensities,full.precursor_mz)]
    full = full.loc[full.usable.ge(5)]
    choose = probe.loc[probe.identity.isin(full.identity)].groupby('stratum',sort=False).head(limit)
    full = full.loc[full.identity.isin(choose.identity)].copy()
    full['energy'] = pd.to_numeric(full.collision_energy_ev,errors='coerce').fillna(-1)
    full = (full.sort_values(['identity','usable','spectrum_id'],ascending=[True,False,True],kind='stable')
            .drop_duplicates(['identity','adduct','energy','instrument_type'])
            .groupby('identity',sort=False).head(4).copy())
    unique = full.drop_duplicates('identity')[['identity','normalized_smiles','stratum','library','instrument_type']].copy()
    labels = {key:'ext_'+hashlib.sha256(key.encode()).hexdigest()[:16] for key in unique.identity}
    full['molecule_id'] = full.identity.map(labels)
    unique['molecule_id'] = unique.identity.map(labels)
    query_cols = ['molecule_id','spectrum_id','adduct','ionization_mode','precursor_mz','collision_energy_ev',
                  'instrument_type','ms2_mzs','ms2_normalized_intensities']
    if set(unique.identity) & training or not unique.molecule_id.is_unique:
        raise ValueError('Invalid external holdout split')
    return full[query_cols].reset_index(drop=True), unique.set_index('molecule_id')


def summarize(truth, pred):
    rows = truth.copy()
    rows['rank'] = [scored_rank(pred.get(mid, ()),s) for mid,s in rows.normalized_smiles.items()]
    result = {}
    groups = [('all',rows),*rows.groupby('stratum')]
    for name, frame in groups:
        ranks = frame['rank']
        result[name] = dict(n=len(frame), mrr=float((1./ranks.replace(0,np.inf)).mean()),
                            top1=int(ranks.eq(1).sum()), top25=int(ranks.gt(0).sum()))
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-source',type=int,default=36)
    parser.add_argument('--panel-only',action='store_true')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    query, truth = make_panel(args.per_source)
    print('External queries and spectra',len(truth), len(query), truth.stratum.value_counts().to_dict(), flush=True)
    query.to_parquet(OUT/'queries.parquet',index=False)
    truth.to_parquet(OUT/'truth.parquet')
    if args.panel_only:
        return
    features = DATA/'catalogue_engine_replay'
    guesses = run(query, TRAIN, GNPS, next((DATA/'coconut_reference').glob('*.csv')),
                  DATA/'pubchemlite_reference/pubchemlite_structures.parquet', features, DATA/'forward480',OUT,
                  withheld_reference_identities=set(truth.identity))
    rows, report = summarize(truth, guesses)
    if set(guesses) != set(truth.index):
        raise ValueError('Missing external queries')
    rows.to_parquet(OUT/'baseline_ranks.parquet')
    (OUT/'baseline_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('External structure benchmark', report, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
