"""Combine disjoint edits and stress the insertion cost on known full-length controls."""
from importlib import import_module
import pandas as pd
import numpy as np

slots=import_module('226_test_database_slots')
OUT=slots.OUT


def main():
    d=pd.read_csv(OUT/'insertion.csv')
    tail=d[(d.method=='residual')&(d.slot==12)&(d['count']==3)].set_index('mid')
    a=pd.read_csv(slots.DAY/'cross_source/agreement.csv')
    second=a[(a['mode']=='excluding_leader')&(a.threshold==3)].set_index('mid').loc[tail.index]
    assert len(second)==len(tail)==158 and (second.old==tail.before).all()
    assert not ((second.delta!=0)&(tail.delta!=0)).any()
    known=pd.read_csv(slots.DAY/'recall/audit.csv')
    known=known[known.source.isin(['prospective_natural_products','tims_reference_validation'])].copy()
    assert len(known)==211
    known['cost']=known.new_rank.map(lambda x:slots.rr(slots.inserted(x,12,3,0))-slots.rr(x))
    print('No rescue assumed on known controls, original full parent ranks')
    print(known.groupby('source').cost.agg(['size','sum','mean']))
    rng=np.random.default_rng(42)
    rows=[]
    for tag,values in [('agreement',second.delta),('size_correction',tail.delta),('joint',second.delta+tail.delta)]:
        lo,hi=np.quantile(rng.choice(values.values,(20000,len(values))).mean(axis=1),[.025,.975])
        cost=known.cost.sum() if tag!='agreement' else 0
        rows.append(dict(tag=tag,wins=(values>0).sum(),losses=(values<0).sum(),delta=values.mean(),
                         lo=lo,hi=hi,stress=(values.sum()+cost)/369,
                         **values.groupby(tail.source).mean().to_dict()))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'combined.csv',index=False)
    print(result.round(6).to_string(index=False))


if __name__=='__main__':
    main()
