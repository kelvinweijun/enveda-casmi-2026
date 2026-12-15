"""Confirm the fixed, already committed scale correction on a second MassBank split."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from rdkit import RDLogger

balanced=import_module('168_validate_balanced_search')
window=balanced.window
project=window.project
mb=import_module('111_massbank_external_panel')
api=import_module('108_extract_pubchem_annotations')
from casmi.chemistry import neutral_mass
from casmi.pubchem_windows import candidates

DEST=window.OUT/'confirmation'
NOTEBOOK=window.ROOT/'kaggle_balanced_search_531/notebook.ipynb'


def freeze():
    DEST.mkdir(exist_ok=True)
    for sub in ('windows','priors','logits','scores','predictions'):
        (DEST/sub).mkdir(exist_ok=True)
    if not (DEST/'panel.json').exists():
        prior=pd.read_parquet(mb.OUT/'truth.parquet')
        q,t=mb.make_panel(prior)
        if set(t.identity)&set(prior.identity) or not len(t):
            raise ValueError('Invalid confirmation split')
        q.to_parquet(DEST/'queries.parquet',index=False)
        t.to_parquet(DEST/'truth.parquet')
        panel=dict(source=mb.SOURCE_SHA,seed=261212,spectra=len(q),molecules=len(t),
                   strata=t.stratum.value_counts().to_dict(),primary='equal minus parent MRR@25',
                   model=sha256(NOTEBOOK.read_bytes()).hexdigest(),
                   queries=sha256((DEST/'queries.parquet').read_bytes()).hexdigest())
        (DEST/'panel.json').write_text(json.dumps(panel,indent=2)+'\n',encoding='utf8')
    panel=json.loads((DEST/'panel.json').read_bytes())
    if (panel['queries']!=sha256((DEST/'queries.parquet').read_bytes()).hexdigest() or
            panel['model']!=sha256(NOTEBOOK.read_bytes()).hexdigest()):
        raise ValueError('A locked validation input changed')
    print(panel['molecules'],'confirmation molecules',panel['strata'],flush=True)
    q=pd.read_parquet(DEST/'queries.parquet')
    q['mass']=neutral_mass(q.precursor_mz.to_numpy(),q.adduct.to_numpy())
    return q,q.groupby('molecule_id').mass.median().to_dict()


def collect(masses):
    need=[m for m in masses if not (DEST/'priors'/(m+'.parquet')).exists()]
    if not need:
        return
    idx=api.extract.RemoteIndex()
    names={'ik14':'inchikey14','lsid':'lsid','lpmid':'lpmid','src_mask':'src_mask','np':'np','lotus_refs':'lotus_refs'}
    arrays={label:api.extract.RangeArray('pc_'+name+'.npy',api.BASE,api.VERSION) for name,label in names.items()}
    arrays['syn']=np.load(window.ROOT/'tools/_cov_arm/pop/pc_lsynonyms.npy',mmap_mode='r')
    if any(a.size!=idx.mass.size for a in arrays.values()):
        raise ValueError('Annotation and structure versions differ')
    def one(mid):
        m=masses[mid]
        tol=max(.004,15.e-6*m)
        lo,hi=idx.bounds(m-tol,m+tol)
        raw=candidates(idx,m)
        ann=pd.DataFrame({k:v[lo:hi] for k,v in arrays.items()})
        ann['inchikey14']=ann.inchikey14.to_numpy(dtype='S14').astype(str)
        if len(raw)!=len(ann):
            raise ValueError('Inconsistent window')
        for folder,frame in [('windows',raw),('priors',ann)]:
            path=DEST/folder/(mid+'.parquet')
            frame.to_parquet(path.with_suffix('.partial'),index=False)
            path.with_suffix('.partial').replace(path)
    with ThreadPoolExecutor(max_workers=4) as jobs:
        for i,_ in enumerate(jobs.map(one,need),1):
            if i%8==0 or i==len(need):
                print(i,'of',len(need),'PubChem windows verified',flush=True)


def initialize():
    balanced.initialize()
    window.SCORES=DEST/'scores'
    balanced.DEST=DEST/'predictions'
    balanced.replay.DEST=DEST/'predictions'


def search(task):
    _,mid,_,_=task
    for attempt in range(120):
        if (DEST/'priors'/(mid+'.parquet')).exists():
            break
        time.sleep(5)
    else:
        raise TimeoutError('Missing aligned window for '+mid)
    if not (window.SCORES/(mid+'.parquet')).exists():
        window.compute(task,study=DEST)
    frame=pd.read_parquet(window.SCORES/(mid+'.parquet'))
    path=balanced.DEST/(mid+'.json')
    if path.exists():
        return mid
    # Use the exact gate and ranking implementation from the development experiment.
    parent=balanced.replay.predict(frame,balanced.pool)
    balanced.compute(mid,parent['orders']['parent'])
    return mid


def run(masses):
    pool=pd.read_parquet(window.OUT/'pool_meta.parquet',columns=['key','smiles','mass'])
    tasks=[]
    for mid,m in masses.items():
        for ppm in (10.,30.):
            eps=m*ppm*1.e-6
            a,b=pool.mass.searchsorted(m-eps),pool.mass.searchsorted(m+eps,side='right')
            if b>a:
                break
        tasks.append(('MassBank',mid,m,pool.iloc[a:b].copy()))
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as workers:
        for i,req in enumerate(as_completed([workers.submit(search,t) for t in tasks]),1):
            req.result()
            if i%5==0 or i==len(tasks):
                print(i,'of',len(tasks),'locked rankings',flush=True)
    truth=pd.read_parquet(DEST/'truth.parquet')
    truth['in_pool']=truth.identity.isin(pool.key)
    for mid,answer in truth.identity.items():
        order=json.loads((DEST/'predictions'/(mid+'.json')).read_bytes())
        for k,v in order.items():
            truth.at[mid,k]=v.index(answer)+1 if answer in v else 0
    truth.to_parquet(DEST/'ranks.parquet')
    stats={name:balanced.replay.gate.paired(g.parent,g.equal) for name,g in
           [('all',truth),*truth.groupby('stratum'),('outside',truth[~truth.in_pool]),('inside',truth[truth.in_pool])] if len(g)}
    (DEST/'report.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(stats['all'],flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    q,masses=freeze()
    if '--collect' in sys.argv:
        collect(masses)
    if '--project' in sys.argv:
        import torch
        torch.set_num_threads(4)
        project.verify()
        project.project(q,DEST/'logits')
    if '--rank' in sys.argv:
        run(masses)
