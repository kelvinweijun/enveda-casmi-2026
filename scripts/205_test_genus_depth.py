"""Test extending the rank-2 isomer correction while preserving first place and every formula."""
from collections import Counter
from importlib import import_module
import json
import math
import pandas as pd
from rdkit import RDLogger

parent=import_module('202_compare_first_parents')
study=parent.study
OUT=parent.DATA/'genus_depth'


def deepen(form,deg,votes,lifts,mode):
    order=list(range(len(form)))
    for f in sorted(set(form[1:8])):
        if not f:
            continue
        slots=[i for i in range(1,min(len(form),8)) if form[i]==f]
        if len(slots)<2:
            continue
        for j,a in enumerate(slots):
            inc=order[a]
            if mode=='missing' and deg[inc]:
                continue
            for b in slots[j+1:]:
                cand=order[b]
                if votes[cand]<2 or deg[cand]<=deg[inc]:
                    continue
                if mode=='depth':
                    if deg[cand]<3*deg[inc]+2 or votes[cand]<=votes[inc]:
                        continue
                if mode=='specific':
                    if lifts[cand]<=lifts[inc]+math.log(3):
                        continue
                order[a],order[b]=cand,inc
                break
    return order


def evaluate(cases,links,global_counts,global_size,scale):
    earlier=parent.score(cases,links,scale)
    anc=Counter(cases[m][1][d['order'][0]] for m,d in earlier.items())
    freq=Counter(g for k in anc for g in links.get(k,()))
    result=[]
    for mid,item in earlier.items():
        form,ids,y,r,idx,name=cases[mid]
        order=item['order']
        top=[ids[j] for j in order[:8]]
        own=links.get(top[0],())
        deg=[];votes=[];lifts=[]
        for k in top:
            groups=links.get(k,())
            ns={g:freq[g]-int(g in own)-int(k in anc and k!=top[0]) for g in groups}
            votes.append(max(ns.values(),default=0))
            deg.append(len(groups))
            # Penalise genera which appear in many LOTUS structures or are tested many times.
            lift=max([0.]+[math.log((n+.5)/(.5+global_counts[g]*len(anc)/global_size))-.25*math.log(len(groups))
                            for g,n in ns.items() if n>=2])
            lifts.append(lift)
        row=dict(mid=mid,source=name,base=item['before'])
        for mode in ('missing','depth','specific'):
            fs=[form[j] for j in order[:8]]
            v=deepen(fs,deg,votes,lifts,mode)
            assert v[0]==0 and sorted(v)==list(range(len(top))) and [fs[j] for j in v]==fs
            new=[order[j] for j in v]+order[8:]
            row[mode]=new.index(y)+1 if y>=0 else 0
            row[mode+'_changed']=new!=order
        result.append(row)
    return pd.DataFrame(result)


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    rows=[]
    size=None
    for label,cases,links in parent.panels():
        if size is None:
            global_counts=Counter(g for groups in links.values() for g in groups)
            size=len(links)
        for scale in (.31,.87):
            table=evaluate(cases,links,global_counts,size,scale)
            rows.append(table.assign(panel=label,scale=scale))
    frame=pd.concat(rows,ignore_index=True)
    frame.to_csv(OUT/'ranks.csv',index=False)
    report={}
    for (panel,scale),g in frame.groupby(['panel','scale']):
        metrics={tag:dict(study.val.paired(g.base,g[tag]),edits=int(g[tag+'_changed'].sum()))
                 for tag in ('missing','depth','specific')}
        report[f'{panel}/{scale}']=metrics
        print(panel,scale,' '.join(f"{tag} {r['edits']} {r['wins']}/{r['losses']} {r['delta']:+.5f}" for tag,r in metrics.items()))
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
