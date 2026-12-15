"""Compare formula-preserving promotions with the scored 0.533 order fixed through rank one."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

risk=import_module('206_first_risk')
parent=risk.parent
OUT=parent.DATA.parent/'silver_dec14/protected'
MODES=['leader','second','both','presence','catalogue','absent','superior','vote','nearest','same_initial','protected']


def promote(form,count,score,mode):
    order=list(range(len(form)))
    if mode not in MODES:
        raise ValueError(mode)
    if len(order)<3 or not form[1]:
        return order
    for j in range(2,min(len(order),8)):
        if form[j]!=form[1]:
            continue
        first=form[0]==form[j] and count[j]>count[0] and score[j]>score[0]
        second=count[j]>count[1] and score[j]>score[1]
        if mode=='protected' and not (form[j]==form[0] and second and count[j]>count[0]):
            continue
        if mode=='leader' and not first:
            continue
        if mode=='second' and not second:
            continue
        if mode=='both' and not (first and second):
            continue
        if mode=='presence' and not (second and count[1]==0):
            continue
        if mode=='catalogue' and not (count[j]>0 and count[1]==0):
            continue
        if mode=='absent' and not (second and count[1]==0 and count[0]==0):
            continue
        if mode=='superior' and not (second and count[j]>count[0]):
            continue
        if mode=='vote' and not (first and count[j]>count[1]):
            continue
        if mode=='nearest' and not (second and j==2):
            continue
        if mode=='same_initial' and not (second and form[j]==form[0]):
            continue
        order[1],order[j]=order[j],order[1]
        break
    return order


def evaluate(panel,cases,links,scenario):
    scored=parent.score(cases,links,.31)
    output=[]
    for mid,row in scored.items():
        form,ids,y,r,idx,name=cases[mid]
        o=row['order']
        fs=[form[j] for j in o]
        deg=[len(links.get(ids[j],())) for j in o]
        active=r is not None and len(r['jn4'])>0
        val=[r['signal'][j] for j in o] if active else None
        result=dict(mid=mid,scenario=scenario,panel=panel,source=name,base=row['before'],active=active)
        for mode in MODES:
            order=promote(fs,deg,val,mode) if active else list(range(len(fs)))
            assert order[0]==0 and [fs[j] for j in order]==fs
            new=[o[j] for j in order]
            result[mode]=new.index(y)+1 if y>=0 else 0
            result[mode+'_edit']=new!=o
        output.append(result)
    return output


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    RDLogger.DisableLog('rdApp.*')
    records=[]
    for panel,cases,links in risk.cases():
        records.extend(evaluate(panel,cases,links,'base'))
        if panel=='mixed':
            for policy in ('c2','tail'):
                other={m:(f,ids,y,r,parent.study.val.post.incumbent(np.array(r['scores'])[:,8:],f,policy),name)
                       for m,(f,ids,y,r,idx,name) in cases.items()}
                records.extend(evaluate(panel,other,links,policy))
        print(panel,flush=True)
    df=pd.DataFrame(records)
    df.to_csv(OUT/'ranks.csv',index=False)
    summary=[]
    for (scenario,panel),g in df.groupby(['scenario','panel']):
        for mode in MODES:
            r=parent.study.val.paired(g.base,g[mode])
            summary.append(dict(panel=panel,scenario=scenario,policy=mode,edits=int(g[mode+'_edit'].sum()),**r))
    s=pd.DataFrame(summary)
    s.to_csv(OUT/'summary.csv',index=False)
    s['group']=s.panel+'_'+s.scenario
    s['wl']=[f'{x.edits}:{x.wins}/{x.losses}' for x in s.itertuples()]
    print(s.pivot(index='policy',columns='group',values='wl').to_string())


if __name__=='__main__':
    main()
