"""Score independently labeled experimental queries against the original pool and full PubChem tier."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from importlib import import_module
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
project=import_module('160_project_outside_pool')
DATA=project.DATA
OUT=project.OUT
SCORES=OUT/'scores'


def inputs():
    for source,q in project.query_sets():
        from casmi.chemistry import neutral_mass
        q=q.copy()
        q['neutral']=neutral_mass(q.precursor_mz.to_numpy(),q.adduct.to_numpy())
        for mid,frame in q.groupby('molecule_id'):
            yield source,mid,float(frame.neutral.median())


def compute(task,study=None):
    from analog_research.outside_pool.code.casmi import chem
    RDLogger.DisableLog('rdApp.*')
    source,mid,mass,parents=task
    dest=study if study is not None else OUT
    with np.load(dest/'logits'/(mid+'.npz')) as saved:
        z=saved['z']
        n=int(saved['n'])
        views=saved['views']
        models=.75*(views[:,:n].mean(1)+views[:,n:].mean(1))
        single=views.mean(0)*1.5
    if not np.allclose(models.mean(0),z,atol=.0001):
        raise ValueError('Model averages diverged')
    bits=np.load(OUT/'fp_bits.npy')
    e=bits<4096
    folder='full_pubchem/external' if source=='GNPS' else 'pubchem_confirmation/windows'
    location=DATA/folder if study is None else study/'windows'
    raw=pd.read_parquet(location/(mid+'.parquet'))
    ann=pd.read_parquet(dest/'priors'/(mid+'.parquet'))
    if len(ann)!=len(raw):
        raise ValueError('PubChem annotations are misaligned')
    raw=raw.join(ann)
    raw=raw.loc[raw.mass.sub(mass).abs().le(mass*1.e-5)].reset_index(drop=True)
    raw['prior']=(raw.lsid.astype(float)+raw.lpmid.astype(float)+.5*((raw.src_mask.astype(int)&1)!=0)
                  +(raw['np']!=0).astype(float)+.5*np.log1p(raw.lotus_refs.astype(float))+.5*raw.syn)
    raw['docs']=.12*np.minimum(raw.lsid.astype(float),np.log(201.))+.30*np.minimum(raw.lpmid.astype(float),np.log(81.))
    count=len(raw)
    mols=[Chem.MolFromSmiles(s) for s in raw.smiles]
    valid=np.flatnonzero([m is not None for m in mols])
    partial=np.full(count,-np.inf)
    gen=chem._fp_gens()['ecfp4']
    with threadpool_limits(limits=1):
        for start in range(0,len(valid),512):
            ix=valid[start:start+512]
            selected=np.stack([gen.GetFingerprintAsNumPy(mols[i])[bits[e]] for i in ix])
            partial[ix]=selected@z[e]
        top=valid[np.argsort(-partial[valid],kind='stable')[:5000]]
        high=valid[np.argsort(-raw.prior.to_numpy()[valid],kind='stable')[:200]]
        keep=np.union1d(top,high)
        pc=raw.iloc[keep].copy()
        pc['origin']='database'
        pc['partial']=partial[keep]
        parents=parents.copy()
        parents['origin']='pool'
        whole=pd.concat([pc,parents],ignore_index=True)
        projections=np.column_stack([z,models.T,single.T])
        scores=np.full((len(whole),projections.shape[1]),np.nan)
        fpbits=np.zeros(len(whole),np.int32)
        for start in range(0,len(whole),256):
            block=whole.smiles.iloc[start:start+256]
            fps=[chem.raw_fingerprint(s) for s in block]
            indexes=[i for i,fp in enumerate(fps) if fp is not None]
            if not indexes:
                continue
            matrix=np.stack([fps[i][bits] for i in indexes]).astype(np.float32)
            idx=start+np.asarray(indexes)
            scores[idx]=matrix@projections
            fpbits[idx]=matrix.sum(1)
    whole['bit_count']=fpbits
    whole['precursor']=mass
    whole['window_count']=count
    for i,key in enumerate(['fz','A','B','fold0']+['scan_'+str(i) for i in range(len(single))]):
        whole[key]=scores[:,i]
    path=dest/'scores'/(mid+'.parquet')
    tmp=path.with_suffix('.partial')
    whole.loc[whole.fz.notna()].to_parquet(tmp,index=False)
    tmp.replace(path)
    return len(pc),len(parents)


def main():
    project.verify()
    alignment=json.loads((OUT/'alignment.json').read_bytes())
    if len(alignment)<8 or min(x['cosine'] for x in alignment.values())<.995:
        raise ValueError('Validate the model projections first')
    pool=pd.read_parquet(OUT/'pool_meta.parquet',columns=['key','smiles','mass'])
    if not pool.mass.is_monotonic_increasing:
        raise ValueError('Pool needs an ordered mass index')
    SCORES.mkdir(exist_ok=True)
    tasks=[]
    for source,mid,mass in inputs():
        if (SCORES/(mid+'.parquet')).exists():
            continue
        if not (OUT/'priors'/(mid+'.parquet')).exists():
            raise ValueError('Missing annotations for '+mid)
        for ppm in (10,30):
            eps=mass*ppm*1.e-6
            lo=pool.mass.searchsorted(mass-eps)
            hi=pool.mass.searchsorted(mass+eps,side='right')
            if hi>lo:
                break
        tasks.append((source,mid,mass,pool.iloc[lo:hi].copy()))
    print('Remaining mass windows',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures=[executor.submit(compute,task) for task in tasks]
        for i,future in enumerate(as_completed(futures),1):
            future.result()
            if i%8==0 or i==len(tasks):
                print(i,'of',len(tasks),'mass windows scored',flush=True)


if __name__=='__main__':
    main()
