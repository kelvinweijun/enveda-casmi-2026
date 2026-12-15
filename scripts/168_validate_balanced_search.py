"""Re-rank the PubChem tier only, preserving original raw margins and the main pool order."""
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

joint=import_module('165_compare_standardized_models')
replay=joint.replay
window=replay.window
DEST=window.OUT/'balanced'


def balanced_scores(components):
    def std(x):
        return (x-x.mean(axis=0))/np.maximum(x.std(axis=0),1.e-8)
    return std(std(np.asarray(components,dtype=float)).mean(axis=1))


def initialize():
    global pool
    RDLogger.DisableLog('rdApp.*')
    pool=set(pd.read_parquet(window.OUT/'pool_meta.parquet',columns=['key']).key)


def compute(mid,parent=None):
    path=DEST/(mid+'.json')
    if path.exists():
        return
    f=pd.read_parquet(window.SCORES/(mid+'.parquet'))
    if parent is None:
        parent=json.loads((replay.DEST/(mid+'.json')).read_bytes())['orders']['parent']
    main=f[f.origin.eq('pool')].sort_values('fz',ascending=False,kind='stable')
    db=f[f.origin.eq('database')].reset_index(drop=True).copy()
    peak=main.fz.max() if len(main) else -np.inf
    base=pd.DataFrame(dict(candidate_key=main.key.drop_duplicates().tolist()[:25],lib_max=0.))
    def outside(score,limit):
        chosen={}
        for i in np.argsort(-score,kind='stable'):
            k=connectivity(db.smiles.iat[i])
            if k and k not in pool and k not in chosen:
                chosen[k]=int(i)
                if len(chosen)==limit:
                    break
        return chosen
    raw=outside(db.fz.to_numpy(),1)
    raw_peak=db.fz.iat[next(iter(raw.values()))] if raw else -np.inf
    def rank(score):
        selected=outside(score,25)
        g=db.iloc[list(selected.values())].copy()
        g['identity']=list(selected)
        g['S']=score[list(selected.values())]
        g['pop']=g.prior
        g['fpnet_score']=g.fz
        if base.empty:
            return list(selected)
        return replay.gate.merge(base,g,peak,raw_peak,'control')
    data=dict(parent=parent)
    if raw:
        x=db[replay.MODELS].to_numpy(float)
        prior=.15*db.prior.to_numpy(float)
        saved=rank(joint.normalized(db.fz.to_numpy(float))+prior)
        if saved!=parent:
            raise ValueError('Proxy baseline does not reproduce for '+mid)
        equal=balanced_scores(x)
        data['equal']=rank(equal+prior)
        data['pair']=rank(balanced_scores(x[:,:2])+prior)
        shuffled=x.copy()
        shuffled[:,2]=np.random.default_rng(int(mid.split('_')[-1][:8],16)).permutation(x[:,2])
        data['permuted']=rank(balanced_scores(shuffled)+prior)
        data['half']=rank(.5*(equal+joint.normalized(db.fz.to_numpy(float)))+prior)
    else:
        data.update({k:parent for k in ['equal','pair','permuted','half']})
    data['keep_first']=parent[:1]+[k for k in data['equal'] if k not in parent[:1]][:24]
    data['keep_two']=parent[:2]+[k for k in data['equal'] if k not in parent[:2]][:23]
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data)+'\n',encoding='utf8')
    tmp.replace(path)


def grade():
    df=pd.read_parquet(replay.DEST/'ranks.parquet').set_index('molecule_id')
    for mid,row in df.iterrows():
        data=json.loads((DEST/(mid+'.json')).read_bytes())
        for k,order in data.items():
            value=order.index(row.identity)+1 if row.identity in order else 0
            if k=='parent' and value!=row.parent:
                raise ValueError('Reference changed')
            df.at[mid,k]=value
            df.at[mid,k+'_change']=int(order[:1]!=data['parent'][:1])
    df.to_parquet(DEST/'ranks.parquet')
    report={}
    for label,g in [('all',df),('inside',df[df.in_pool]),('outside',df[~df.in_pool]),*df.groupby('source')]:
        report[label]={k:dict(**replay.gate.paired(g.parent,g[k]),first_changes=int(g[k+'_change'].sum())) for k in data}
        print(label,[(k,round(m['delta'],4),m['wins'],m['losses'],m['first_changes']) for k,m in report[label].items()])
    (DEST/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as executor:
        jobs=[executor.submit(compute,mid) for _,mid,_ in reversed(list(window.inputs()))]
        for i,job in enumerate(as_completed(jobs),1):
            job.result()
            if i%16==0:
                print('Model balance',i,flush=True)
    grade()
