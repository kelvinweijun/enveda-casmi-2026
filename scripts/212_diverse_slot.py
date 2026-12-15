"""Compare one missing candidate against frozen full-length searches."""
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
OUT=DATA/'silver_dec14/diverse'


def records():
    saved=pd.read_csv(DATA/'silver_dec14/recall/audit.csv')
    papers=pd.read_csv(DATA/'silver_dec13/second_slot/matched_ranks.csv').set_index('mid').papers
    for name,g in saved.groupby('source'):
        known=name in ('prospective_natural_products','tims_reference_validation')
        if known:
            panels=json.loads(next((DATA/name).glob('scorer_lists*')).read_bytes())
        for item in g.itertuples():
            mid=item.mid
            if known:
                c=panels[mid]['channels']
            else:
                root=DATA/'outside_pool'
                path=root/('confirmation' if name=='confirmation' else '')/'scores'/(mid+'.parquet')
                frame=pd.read_parquet(path)
                db=frame.loc[frame.origin.eq('database')].copy()
                db['spec']=(db.fz-db.fz.mean())/(db.fz.std(ddof=0)+1e-9)+.15*db.prior
                c=dict(parent=json.loads((DATA/'neural_replay/full'/(mid+'.json')).read_bytes())['keys'])
                for channel,col in [('library','spec'),('documentation','docs')]:
                    order=[]
                    for s in db.sort_values(col,ascending=False,kind='stable').smiles:
                        k=connectivity(s)
                        if k and k not in order:
                            order.append(k)
                        if len(order)==3:
                            break
                    c[channel]=order
            assert (item.identity in c['parent'])==bool(item.new_rank)
            yield name,mid,c,[item.identity],0.,papers[mid]
    for stress in ['none','low_documentation','absent_from_database']:
        for rec in json.loads((DATA/'conditional_search'/('outsiders_'+stress+'.json')).read_bytes()):
            yield stress+'/'+rec['domain'],rec['molecule'],rec['channels'],rec['truth'],rec['library_max'],np.nan


def propose(parent,docs,library,policy):
    if policy=='missing_head':
        return docs[0] if docs and docs[0] not in parent else None
    if policy=='doc3':
        return next((k for k in docs[:3] if k and k not in parent),None)
    if policy=='library3':
        return next((k for k in library[:3] if k and k not in parent),None)
    if policy=='consensus':
        return next((k for k in docs[:3] if k and k in library[:3] and k not in parent),None)
    raise KeyError(policy)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    result=[]
    for name,mid,c,truth,lib,papers in records():
        parent=c['parent'][:25]
        def rank(order):
            return next((i for i,k in enumerate(order,1) if k in truth),0)
        before=rank(parent)
        for policy in ['missing_head','doc3','library3','consensus']:
            k=propose(parent,c['documentation'],c['library'],policy) if lib<.8 else None
            for slot in (5,12,25):
                updated=parent.copy()
                if k:
                    updated.insert(slot-1,k)
                    updated=updated[:25]
                assert updated[:4]==parent[:4] or len(parent)<4
                after=rank(updated)
                result.append(dict(source=name,mid=mid,policy=policy,slot=slot,papers=papers,
                    changed=bool(k),before=before,after=after,
                    delta=(1/after if after else 0)-(1/before if before else 0),
                    recovered=before==0 and after>0,hurt=bool(before and (not after or after>before)),
                    lost=before>0 and after==0))
    df=pd.DataFrame(result)
    df.to_csv(OUT/'ranks.csv',index=False)
    def summarize(d,keys):
        return d.groupby(keys,dropna=False).agg(n=('mid','size'),changed=('changed','sum'),
              recovered=('recovered','sum'),hurt=('hurt','sum'),lost=('lost','sum'),delta=('delta','mean'))
    s=summarize(df,['source','policy','slot'])
    s.to_csv(OUT/'summary.csv')
    external=df.loc[~df.source.str.contains('/')].copy()
    external['publication_group']=np.select([external.papers.isna(),external.papers.lt(10)],['unknown','low'],default='high')
    by=summarize(external,['publication_group','policy','slot'])
    by.to_csv(OUT/'publications.csv')
    print(s.query("slot==12 and policy=='missing_head'").round(5).to_string())
    print(by.query("slot==12").round(5).to_string())


if __name__=='__main__':
    main()
