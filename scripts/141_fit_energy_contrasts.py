"""Learn atom-pair changes using both the mean spectrum and the collision-energy response."""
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
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.analogue_neighborhood import index_spectra
from casmi.energy_contrasts import choose_pairs, design, input_matrix, project, scalar_energy
from casmi.isomer_contrasts import canonical_axes,feature_bins,margins,pairs,representation
from casmi.structural_properties import ADDUCT

DATA = ROOT/'analog_research'
OUT = DATA/'energy_contrasts'
TRAIN = ROOT/'tools/_compdl/train.parquet'
IDENTITIES = ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
base = import_module('134_fit_isomer_contrasts')


def select():
    selection = pd.read_parquet(DATA/'native_fingerprints/fitted_identities.parquet')
    selection = selection.groupby('adduct',observed=True,group_keys=False).sample(n=22000,random_state=261211)
    identity = pd.read_parquet(IDENTITIES,columns=['inchikey14','scorer_key','identity_group','formula','smiles'])
    excluded = import_module('114_fit_diagnostic_fingerprints').holdout()
    blocked = set(identity.loc[identity.inchikey14.isin(excluded) | identity.scorer_key.isin(excluded),'identity_group'])
    if set(selection.identity_group) & blocked:
        raise ValueError('An evaluation structure entered training')
    selection = selection[['inchikey14','identity_group','adduct']].merge(
        identity[['inchikey14','formula','smiles']].drop_duplicates('inchikey14'),on='inchikey14',validate='many_to_one')
    keys = pa.array(sorted(selection.inchikey14.unique()))
    blocks = []
    cols = ['ingest_lib','inchikey14','adduct','instrument_type','num_peaks','collision_energy_ev']
    start = 0
    for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=65536,columns=cols,use_threads=False):
        usable = pc.and_(pc.equal(batch['ingest_lib'],'enveda-180'),pc.is_in(batch['inchikey14'],value_set=keys))
        ix = pc.indices_nonzero(usable)
        if len(ix):
            frame = batch.take(ix).to_pandas().rename(columns={'inchikey14':'molecule_id'})
            frame['row'] = ix.to_numpy()+start
            frame['ev'] = frame.collision_energy_ev.map(scalar_energy)
            frame['instrument_type'] = frame.instrument_type.astype('string').fillna('unknown')
            blocks.append(frame.drop(columns=['collision_energy_ev','ingest_lib']))
        start += len(batch)
    clean = choose_pairs(pd.concat(blocks,ignore_index=True))
    selected = clean.merge(selection.rename(columns={'inchikey14':'molecule_id','identity_group':'group'}),
                           on=['molecule_id','adduct'],validate='one_to_one')
    selected = selected.loc[selected.formula.notna() & selected.smiles.notna()].reset_index(drop=True)
    return selected


def formula_ranks(query, chem, metadata):
    rank = np.zeros(len(query),dtype=float)
    for _,ids in metadata.groupby('formula',sort=False,observed=True).indices.items():
        if len(ids)<2:
            continue
        sc = query[ids] @ chem[ids].T
        # Average ties symmetrically for collisions in the structural representation.
        correct = np.diag(sc)
        ahead = (sc > correct[:,None]+1.e-7).sum(axis=1)
        tied = np.isclose(sc,correct[:,None],atol=1.e-7,rtol=0.).sum(axis=1)
        rank[ids] = 1.+ahead+.5*(tied-1)
    return rank


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/'selected_pairs.parquet'
    if path.exists():
        selected = pd.read_parquet(path)
    else:
        selected = select()
        selected.to_parquet(path,index=False)
    rows = np.unique(selected[['low','high']].to_numpy())
    bank = index_spectra(TRAIN,pd.DataFrame(index=rows))
    print('energy pairs',len(selected),'distinct scans',len(rows),flush=True)
    report = {}
    for mode,adduct in ADDUCT.items():
        d = selected.loc[selected.adduct.eq(adduct)].reset_index(drop=True)
        d['collection'] = d.lo_ev.round().astype(int).astype(str)+'_'+d.hi_ev.round().astype(int).astype(str)
        d['instrument'] = d.instrument_type
        d['energy'] = (d.lo_ev+d.hi_ev)/2.
        ix = np.searchsorted(rows,d[['low','high']].to_numpy())
        if not np.array_equal(rows[ix],d[['low','high']].to_numpy()):
            raise ValueError('Collision-energy scan rows moved')
        lo,hi = bank[ix[:,0]],bank[ix[:,1]]
        matched = pairs(d)
        folds = d.formula.map(base.fold).to_numpy()
        partition = folds[matched[:,0]]
        if not np.array_equal(partition,folds[matched[:,1]]):
            raise ValueError('Isomer comparisons cross formula splits')
        training,cal,held = (matched[k] for k in (partition>=2,partition==1,partition==0))
        bins = feature_bins(bank,np.unique(ix[np.unique(training)]),per_block=128)
        mean,change = design(lo,hi,bins,d.width)
        representation.cache_clear()
        Y = np.stack([representation(s,'atom_pair') for s in d.smiles])
        diag, replay = {}, {}
        for arm in ('mean','ordered','reversed'):
            input_ = input_matrix(mean,change,arm)
            if arm!='reversed':
                model = canonical_axes(input_,Y,training)
                model['bins'] = bins
            pred = project(input_,model)
            chem = Y @ model['structural_axis']
            cm,_ = margins(pred,chem,cal)
            if arm!='reversed':
                hi_temp = 20./max(np.std(cm),1.e-8)
                model['temperature'] = float(minimize_scalar(lambda t:np.logaddexp(0.,-t*cm).mean(),
                                                           bounds=(0.,hi_temp),method='bounded').x)
                threshold = float(np.quantile(np.abs(cm),.9))
                model['confidence'] = threshold
                np.savez_compressed(OUT/(mode+'_'+arm+'.npz'),**model)
            m,assignment = margins(pred,chem,held)
            grade = base.assess(m,assignment,float(model['confidence']))
            take = np.flatnonzero(folds==0)
            validated = d.iloc[take].reset_index(drop=True)
            ranks = formula_ranks(pred[take],chem[take],validated)
            replay[arm] = ranks
            grade['formula_queries'] = int(np.sum(ranks>0))
            grade['formula_mrr'] = float(np.mean(np.where(ranks[ranks>0]<=25,1./ranks[ranks>0],0.)))
            diag[arm] = grade
        estimates = {}
        for alternate in ('mean','reversed'):
            ok = replay['ordered']>0
            rr = lambda r:np.where(r<=25,1./r,0.)
            delta = rr(replay['ordered'][ok])-rr(replay[alternate][ok])
            frame = pd.DataFrame(dict(formula=validated.formula[ok].to_numpy(),delta=delta))
            grouped = frame.groupby('formula').delta.agg(['sum','count'])
            resample = np.random.default_rng(261211).integers(len(grouped),size=(3000,len(grouped)))
            distribution = grouped['sum'].to_numpy()[resample].sum(axis=1)/grouped['count'].to_numpy()[resample].sum(axis=1)
            estimates[alternate] = dict(delta=float(delta.mean()),ci95=np.quantile(distribution,[.025,.975]).tolist())
        report[mode] = dict(scans=len(d)*2,training_pairs=len(training),validation_pairs=len(cal),test_pairs=len(held),
                            strict_test_formulas=int(validated.formula[replay['ordered']>0].nunique()),
                            metrics=diag,ordered_differences=estimates)
        print(mode,len(training),len(held),{k:round(v['formula_mrr'],5) for k,v in diag.items()},estimates,flush=True)
    (OUT/'fit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=3):
        main()
