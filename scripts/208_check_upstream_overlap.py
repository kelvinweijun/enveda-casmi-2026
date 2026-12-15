"""Challenge first-place corrections after removing gains already explained by the C2 stage."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

risk=import_module('206_first_risk')
parent=risk.parent
OUT=parent.DATA/'upstream_overlap'


def rerank(cases):
    # Worst overlap scenario: allow every scored list the original unanimous
    # same-formula move without a 15-list cap or an ICE coverage exclusion.
    updates={}
    for mid,(form,ids,y,r,idx,name) in cases.items():
        order=list(idx)
        if r is not None and len(r['jn4']) and len(order)>1:
            x=np.asarray(r['scores'])[:,8:]
            margin=x-x[order[0]]
            choices=[j for j in order[1:] if form[j]==form[order[0]] and ids[j]!=ids[order[0]]
                     and np.min(margin[j])>0]
            if choices:
                k=max(choices,key=lambda j:(np.min(margin[j]),float(margin[j]@[.48,.22,.16,.14])))
                order.remove(k)
                order.insert(0,k)
        updates[mid]=(form,ids,y,r,order,name)
    return updates


def actions(order,form,ids,r,links):
    tags=['direct','majority','extend','second','strongest']
    result=dict.fromkeys(tags,-1)
    if r is None or not len(r['jn4']) or len(order)<2:
        return result
    a=order[0]
    x=np.asarray(r['scores'])
    for j in order[1:4]:
        if (not form[j] or form[j]!=form[a] or len(links.get(ids[j],()))<=len(links.get(ids[a],()))
            or r['signal'][j]<=r['signal'][a]):
            continue
        if j==order[1]:
            result['direct']=j
        beat=x[j]>x[a]
        if beat[:8].sum()<=4 or beat[8:].sum()<=2:
            continue
        if j==order[1]:
            result['majority']=j
        if result['extend']<0:
            result['extend']=j
            if j!=order[1]:
                result['second']=j
        if result['strongest']<0 or r['signal'][j]>r['signal'][result['strongest']]:
            result['strongest']=j
    return result


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    all_rows=[]
    for label,raw,links in risk.cases():
        for stage,cases in [('frozen',raw),('saturated',rerank(raw))]:
            current=parent.score(cases,links,.31)
            for mid,row in current.items():
                form,ids,y,r,idx,name=cases[mid]
                record=dict(mid=mid,panel=label,stage=stage,source=name,before=row['before'],
                            upstream=raw[mid][4][0]!=idx[0])
                plans=actions(row['order'],form,ids,r,links)
                for tag,b in plans.items():
                    order=row['order'].copy()
                    if b>=0:
                        slot=int(tag=='second')
                        j=order.index(b)
                        order[slot],order[j]=order[j],order[slot]
                    record[tag]=order.index(y)+1 if y>=0 else 0
                    record[tag+'_edit']=b>=0
                all_rows.append(record)
    df=pd.DataFrame(all_rows)
    df.to_csv(OUT/'ranks.csv',index=False)
    data={}
    for (stage,panel),g in df.groupby(['stage','panel']):
        metrics={tag:dict(parent.study.val.paired(g.before,g[tag]),edits=int(g[tag+'_edit'].sum())) for tag in plans}
        data[stage+'/'+panel]=metrics
        print(stage,panel,int(g.upstream.sum()),' '.join(f"{tag} {v['edits']}:{v['wins']}/{v['losses']}" for tag,v in metrics.items()))
    (OUT/'report.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
