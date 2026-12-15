"""Can database scorers identify safe runner-up promotions on a frozen top eight?"""
from collections import Counter
from importlib import import_module
import json
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

model=import_module('224_cross_source_search')
OUT=model.OUT


def decision(row,votes,threshold):
    if not votes or len(row['keys'])<3:
        return 2
    key,count=Counter(votes).most_common(1)[0]
    if count<threshold or key not in row['keys'][2:]:
        return 2
    j=row['keys'].index(key)
    if not row['forms'][1] or row['forms'][j]!=row['forms'][1]:
        return 2
    return j+1


def main():
    weights=pd.read_csv(OUT/'coefficients.csv',index_col=0)
    assert weights.index.tolist()==model.FEATURES
    order={x['mid']:x for x in json.loads((model.DAY/'availability/input.json').read_bytes()) if x['panel']=='mixed'}
    audit=pd.read_csv(model.DAY/'recall/audit.csv')
    results=[]
    for r in audit[audit.source.isin(['GNPS','MassBank','confirmation'])].itertuples():
        row=order[r.mid]
        f,X,scores=model.read(r)
        other='MassBank' if r.source=='GNPS' else 'GNPS'
        scores['transfer']=X@weights[other].to_numpy()
        for mode in ['database','excluding_leader']:
            mask=f.inchikey14.ne(row['keys'][0]).to_numpy() if mode=='excluding_leader' else np.ones(len(f),bool)
            votes=[f.inchikey14.iat[np.argmax(np.where(mask,v,-np.inf))] for v in scores.values()] if mask.any() else []
            for threshold in (3,4):
                dest=decision(row,votes,threshold)
                old=row['base']
                new={dest:2,2:dest}.get(old,old)
                delta=(1/new if new else 0)-(1/old if old else 0)
                results.append(dict(mid=r.mid,source=r.source,mode=mode,threshold=threshold,old=old,new=new,
                                    dest=dest,edited=dest!=2,win=delta>0,loss=delta<0,delta=delta))
    d=pd.DataFrame(results)
    assert len(d)==4*158
    d.to_csv(OUT/'agreement.csv',index=False)
    rng=np.random.default_rng(551)
    summary=[]
    for (mode,threshold),g in d.groupby(['mode','threshold']):
        lo,hi=np.quantile(rng.choice(g.delta.to_numpy(),(20000,len(g))).mean(axis=1),[.025,.975])
        summary.append(dict(mode=mode,threshold=threshold,cases=len(g),edits=g.edited.sum(),
                            wins=g.win.sum(),losses=g.loss.sum(),delta=g.delta.mean(),lo=lo,hi=hi,
                            **g.groupby('source').delta.mean().to_dict()))
    pd.DataFrame(summary).to_csv(OUT/'agreement_summary.csv',index=False)
    print(d.groupby(['mode','threshold','source']).agg(edits=('edited','sum'),wins=('win','sum'),
                losses=('loss','sum'),mrr=('delta','mean')).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
