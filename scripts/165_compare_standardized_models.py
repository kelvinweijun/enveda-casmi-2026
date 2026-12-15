"""A single competition between in-pool and database candidates on a common score scale."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from importlib import import_module
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

replay=import_module('164_validate_external_outsiders')
window=replay.window
DEST=window.OUT/'joint'


def normalized(x):
    return (x-x.mean(axis=0))/np.maximum(x.std(axis=0),1.e-8)


def scores(df,seed):
    raw=normalized(df.fz.to_numpy(float))
    models=normalized(df[replay.MODELS].to_numpy(float))
    equal=normalized(models.mean(axis=1))
    pair=normalized(models[:,:2].mean(axis=1))
    negative=normalized(2*pair+np.random.default_rng(seed).permutation(models[:,2]))
    prior=.15*df.prior.fillna(0).to_numpy(float)
    size=normalized(df.bit_count.to_numpy(float))
    adjust=raw-np.minimum((size*raw).mean(),0.)*size
    return dict(raw=raw,prior=prior,combined=raw+prior,balanced=equal+prior,
                pair=pair+prior,fold=models[:,2]+prior,shuffled=negative+prior,
                complexity=normalized(adjust)+prior,
                half_prior=raw+.5*prior,docs=raw+df.docs.fillna(0).to_numpy(float))


def rank(frame,seed):
    # A structure present in both databases keeps the larger of its two scores.
    cache={}
    result={}
    for name,score in scores(frame,seed).items():
        order={}
        for j in np.argsort(-score,kind='stable'):
            if j not in cache:
                cache[j]=(frame.key.iat[j] if frame.origin.iat[j]=='pool'
                          else connectivity(frame.smiles.iat[j]))
            if cache[j]:
                order[cache[j]]=True
            if len(order)==25:
                break
        result[name]=list(order)
    return result


def compute(mid):
    RDLogger.DisableLog('rdApp.*')
    path=DEST/(mid+'.json')
    if not path.exists():
        frame=pd.read_parquet(window.SCORES/(mid+'.parquet'))
        if frame.empty:
            raise ValueError('No candidates for '+mid)
        data=rank(frame,int(mid.split('_')[-1][:8],16))
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(data)+'\n',encoding='utf8')
        tmp.replace(path)
    return mid


def grade():
    df=pd.read_parquet(replay.DEST/'ranks.parquet').set_index('molecule_id')
    for mid,row in df.iterrows():
        data=json.loads((DEST/(mid+'.json')).read_bytes())
        for k,order in data.items():
            df.at[mid,'joint_'+k]=order.index(row.identity)+1 if row.identity in order else 0
    df.to_parquet(DEST/'ranks.parquet')
    stats={}
    for name,g in [('all',df),('outside',df[~df.in_pool]),('inside',df[df.in_pool]),*df.groupby('source')]:
        stats[name]={k:replay.gate.paired(g.parent,g['joint_'+k]) for k in data}
        for k in ('balanced','pair','shuffled','complexity'):
            stats[name][k+'_vs_combined']=replay.gate.paired(g.joint_combined,g['joint_'+k])
        print(name,{k:round(stats[name][k]['mrr'],4) for k in data},flush=True)
    (DEST/'report.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    queries=list(window.inputs())
    with ProcessPoolExecutor(max_workers=3) as executor:
        jobs=[executor.submit(compute,mid) for _,mid,_ in reversed(queries)
              if (window.SCORES/(mid+'.parquet')).exists()]
        for i,job in enumerate(as_completed(jobs),1):
            job.result()
            if i%16==0:
                print('Joint rankings',i,flush=True)
    if len(jobs)==len(queries) and (replay.DEST/'ranks.parquet').exists():
        grade()
    else:
        print('Rerun after completing all windows and the parent replay')
