"""Replay the same first-place intervention on the measured 0.533 parent and scaled variant."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

native=import_module('198_replay_native_first')
study=import_module('195_test_iter17_transfer')
DATA=study.val.replay.SOURCE
OUT=DATA/'parent_comparison'


def panels():
    records,links=native.inventory()
    scores=json.loads((study.val.OUT/'native_first/outputs.json').read_bytes())
    prior=pd.read_parquet(study.val.replay.DATA/'catalogue_engine_replay/confirmed.parquet')
    for name in native.PANELS:
        cases={}
        for mid,r in records.items():
            if r['panel']!=name:
                continue
            rank=int(prior.at[name+'/'+r['key'],'parent_rank'])
            cases[mid]=(r['forms'],r['ids'],rank-1,scores.get(mid),list(range(len(r['ids']))),name)
        yield name,cases,links
    mixed={}
    for name,items in study.inventory().items():
        d=study.val.replay.DATA/study.val.replay.FOLDERS[name]
        y=pd.read_parquet(d/'truth.parquet').identity
        for mid,(r,keys) in items.items():
            orders,form,mass,ids=study.permutations(r,'fused')
            x=np.array(r['scores'])
            idx=study.val.post.incumbent(x[:,8:],form,'fused')
            pos=keys.index(y[mid]) if y[mid] in keys else -1
            mixed[mid]=(form,ids,pos,r,idx,name)
    yield 'mixed',mixed,links


def score(cases,links,scale):
    orders={}
    for m,(form,ids,y,r,idx,name) in cases.items():
        orders[m]=([idx[i] for i in study.scale.rank(np.asarray(r['signal'])[idx],scale)] if r else idx)
    cohort=[(m,[cases[m][1][i] for i in order[:8]],0) for m,order in orders.items()]
    local={k:links.get(k,()) for _,keys,_ in cohort for k in keys}
    result={}
    for (mid,top,_),votes in zip(cohort,study.bio.study.votes(cohort,local)):
        form,ids,y,r,idx,name=cases[mid]
        order=orders[mid]
        sizes=[len(local[k]) for k in top]
        choice=study.bio.guarded(top,[form[i] for i in order[:8]],sizes,votes,'genus')
        final=[order[i] for i in choice]+order[8:]
        before=final.index(y)+1 if y>=0 else 0
        pair=-1
        if r and len(r['jn4']) and len(final)>=2:
            a,b=final[:2]
            if (form[a] and form[a]==form[b] and len(links.get(ids[b],()))>len(links.get(ids[a],()))
                and r['signal'][b]>r['signal'][a]):
                pair=b
        result[mid]=dict(source=name,order=final,y=y,before=before,pair=pair)
    return result


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    rows=[]
    for label,cases,links in panels():
        low=score(cases,links,.31)
        high=score(cases,links,.87)
        for mid in cases:
            a,b=low[mid],high[mid]
            row=dict(panel=label,mid=mid,source=a['source'],control=a['before'],scaled=b['before'])
            for name,parent,challenger in [('direct',a,a['pair']),('high',b,b['pair']),
                        ('shared',a,a['pair'] if a['pair']==b['pair'] else -1),('transfer',a,b['pair'])]:
                order=parent['order'].copy()
                if challenger>=0:
                    j=order.index(challenger)
                    order[0],order[j]=order[j],order[0]
                row[name]=order.index(a['y'])+1 if a['y']>=0 else 0
                row[name+'_changed']=challenger>=0
            rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'ranks.csv',index=False)
    report={}
    for label,g in list(df.groupby('panel'))+list(df[df.panel.eq('mixed')].groupby('source')):
        report[label]={}
        for tag in ('direct','high','shared','transfer'):
            ctrl=g.scaled if tag=='high' else g.control
            r=dict(study.val.paired(ctrl,g[tag]),edits=int(g[tag+'_changed'].sum()))
            report[label][tag]=r
        print(label, len(g), ' '.join(f"{tag} {x['edits']} {x['wins']}/{x['losses']} {x['delta']:+.5f}" for tag,x in report[label].items()))
    for name in native.PANELS:
        prev=pd.read_csv(native.DEST/(name+'_ranks.csv')).set_index('mid')
        current=df[df.panel.eq(name)].set_index('mid').loc[prev.index]
        assert np.array_equal(current.high,prev.after)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
