"""Per-scan PubChem retrieval on external identities absent from the training catalogue."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity
DATA=ROOT/'analog_research'
OUT=DATA/'silver_dec14/individual_scans'


def retrieve(task):
    name,mid=task
    RDLogger.DisableLog('rdApp.*')
    root=DATA/'outside_pool'/('confirmation' if name=='confirmation' else '')
    with np.load(root/'logits'/(mid+'.npz')) as views:
        n=int(views['n'])
    frame=pd.read_parquet(root/'scores'/(mid+'.parquet'))
    db=frame[frame.origin=='database'].reset_index(drop=True)
    names=[f'scan_{i}' for i in range(n)]
    saved=json.loads((DATA/'neural_replay/full'/(mid+'.json')).read_bytes())
    parent=saved['keys']
    assert n==saved['scans'] and len(parent)==len(set(parent))==25
    record=dict(source=name,mid=mid,n=n,parent=parent,policies={},envelope=[])
    if n<=1 or len(db)<3:
        return record
    x=db[names].to_numpy(float)
    z=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),1.e-8)
    prior=.15*db.prior.to_numpy(float)
    with_prior=z+prior[:,None]
    views=np.argsort(-z,axis=0,kind='stable')[:25].ravel()
    record['envelope']=db.inchikey14.iloc[np.unique(views)].tolist()
    def missing(score):
        # Never use the answer to choose a scan or a structure.
        for i in np.argsort(-score,kind='stable')[:30]:
            k=connectivity(db.smiles.iat[i])
            if k and k not in parent:
                return k
    for tag,score in [('peak',z.max(axis=1)),('median',np.median(z,axis=1)),
                      ('peak_prior',with_prior.max(axis=1)),('median_prior',np.median(with_prior,axis=1))]:
        record['policies'][tag]=missing(score)
    return record


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(DATA/'silver_dec13/second_slot/matched_ranks.csv').query('not in_train').set_index('mid')
    tasks=[(r.source,mid) for mid,r in d.iterrows()]
    assert len(tasks)==158
    cache=OUT/'views.json'
    if not cache.exists():
        with ProcessPoolExecutor(max_workers=3) as workers:
            views=list(workers.map(retrieve,tasks))
        cache.write_text(json.dumps(views))
    results=[]
    for row in json.loads(cache.read_bytes()):
        m=row['mid']
        y=d.at[m,'identity']
        rank=int(d.at[m,'lotus'])
        assert (y in row['parent'])==bool(rank)
        out=dict(source=row['source'],mid=m,n=row['n'],base=rank,
                 raw_envelope=bool(not rank and y in row['envelope']))
        for policy,k in row['policies'].items():
            assert not k or k not in row['parent']
            if not k:
                continue
            out[policy]=12 if y==k else (0 if rank==25 else rank+int(rank>=12))
        results.append(out)
    f=pd.DataFrame(results)
    f.to_csv(OUT/'cases.csv',index=False)
    print('Multi-scan lists',int(f.n.gt(1).sum()),'misses',int((f.n.gt(1)&f.base.eq(0)).sum()),
          'misses with raw answer key among any scan top25',int(f.raw_envelope.sum()))
    for tag in ('peak','median','peak_prior','median_prior'):
        r=f[tag].fillna(f.base)
        diff=1/r.replace(0,np.inf)-1/f.base.replace(0,np.inf)
        print(tag,int(f[tag].notna().sum()),'wins',int(diff.gt(0).sum()),'losses',int(diff.lt(0).sum()),
              'dropped',int((r.eq(0)&f.base.gt(0)).sum()),round(diff.mean(),6))


if __name__=='__main__':
    main()
