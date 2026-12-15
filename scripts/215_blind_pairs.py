"""Can neural votes recover first place when neither isomer has LOTUS coverage?"""
from importlib import import_module
import pandas as pd
import numpy as np
from rdkit import RDLogger

parent=import_module('202_compare_first_parents')
study=parent.study
OUT=parent.DATA.parent/'silver_dec14/blind_pairs'


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True,parents=True)
    records=[]
    mixed=next((cases,links) for panel,cases,links in parent.panels() if panel=='mixed')
    seen=pd.read_csv(parent.DATA/'second_slot/matched_ranks.csv').set_index('mid').in_train
    for policy in ('fused','c2','tail'):
        cases,links=mixed
        cohort={}
        for m,(form,ids,y,r,idx,name) in cases.items():
            x=np.asarray(r['scores'])
            idx=study.val.post.incumbent(x[:,8:],form,policy)
            cohort[m]=(form,ids,y,r,idx,name)
        for m,row in parent.score(cohort,links,.31).items():
            form,ids,y,r,idx,name=cohort[m]
            a,b=row['order'][:2]
            if links.get(ids[a]) or links.get(ids[b]) or form[a]!=form[b] or not r['jn4']:
                continue
            x=np.asarray(r['scores'])
            wins=x[b]>x[a]
            gain=r['signal'][b]-r['signal'][a]
            flags=dict(unanimous=wins[:8].all(),strong=wins[:8].sum()>=7 and wins[8:].sum()>=2,
                       two_majorities=wins[:8].sum()>=5 and wins[8:].sum()>=3)
            records.append(dict(mid=m,policy=policy,source=name,in_train=bool(seen[m]),before=row['before'],
                                modern=wins[:8].sum(),old=wins[8:].sum(),gap=gain,
                                **{k:bool(v and gain>0) for k,v in flags.items()}))
    d=pd.DataFrame(records)
    d.to_csv(OUT/'cases.csv',index=False)
    rows=[]
    for (method,exposure),g in d.groupby(['policy','in_train']):
        for tag in ('unanimous','strong','two_majorities'):
            mask=g[tag]
            wins=(mask&g.before.eq(2)).sum()
            losses=(mask&g.before.eq(1)).sum()
            rows.append(dict(parent=method,training=exposure,rule=tag,n=len(g),changed=mask.sum(),wins=wins,losses=losses))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'summary.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__':
    main()
