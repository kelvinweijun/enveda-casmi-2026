"""Evaluate deeper same-formula challengers relative to the queued direct rule."""
from importlib import import_module
from pathlib import Path
import json
import pandas as pd
import numpy as np
from rdkit import RDLogger

risk=import_module('206_first_risk')
parent=risk.parent
OUT=parent.DATA.parent/'silver_dec14/challenger'


def challenger(seq,forms,degree,signals,policy):
    # Return the position to move and the destination, zero-based.
    if len(seq)<2 or seq[0] not in signals or not forms[0]:
        return None
    for j,s in enumerate(seq[1:8],1):
        if (s not in signals or forms[j]!=forms[0] or degree[j]<=degree[0]
                or signals[s]<=signals[seq[0]]):
            continue
        if j==1:
            return 1,0
        if policy=='direct':
            return None
        if policy=='runner':
            return j,1
        # A deeper candidate must defeat each higher-ranked guess on
        # the spectrum model and exceed its genus coverage.
        if all(x in signals and signals[s]>signals[x] and degree[j]>degree[i]
               for i,x in enumerate(seq[:j])):
            return j,int(policy=='strict_runner')
    return None


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True,parents=True)
    checks=pd.read_csv(risk.OUT/'swaps.csv').query('scale==0.31').set_index(['panel','mid'])
    rows=[]
    for panel,cases,links in risk.cases():
        for mid,result in parent.score(cases,links,.31).items():
            form,ids,y,r,idx,name=cases[mid]
            order=result['order']
            row=dict(panel=panel,source=name,mid=mid,base=result['before'])
            for policy in ('direct','runner','strict_runner','strict_first'):
                move=None
                if r and len(r['jn4']):
                    seq=[r['smiles'][i] for i in order]
                    move=challenger(seq,[form[i] for i in order],[len(links.get(ids[i],())) for i in order],
                                    dict(zip(r['smiles'],r['signal'])),policy)
                new=order.copy()
                if move:
                    j,dest=move
                    new.insert(dest,new.pop(j))
                row[policy]=new.index(y)+1 if y>=0 else 0
                row[policy+'_from']=move[0]+1 if move else 0
                if policy=='direct':
                    assert bool(move)==bool(checks.at[(panel,mid),'direct'])
            rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'cases.csv',index=False)
    reports={}
    for label,g in [*d.groupby('panel'),*d.loc[d.panel.isin(['stress','mixed'])].groupby('source')]:
        reports[label]={}
        for policy in ('runner','strict_runner','strict_first'):
            r=parent.study.val.paired(g.direct,g[policy])
            r['edits']=int(g[policy+'_from'].gt(2).sum())
            reports[label][policy]=r
        print(label,[(k,r['edits'],r['wins'],r['losses'],round(r['delta'],5)) for k,r in reports[label].items()])
    (OUT/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
