"""Test cross-query LOTUS support against occurrence count and degree-matched shuffles.

Hypothesis from Kaggle discussion 765296. This implementation uses no query labels
for anchor choice, no self votes, and counts distinct other first guesses only.
"""
from collections import Counter,defaultdict
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

post=import_module('178_compare_post_neural')
fit=post.fit
DATA=fit.project.DATA
OUT=DATA/'silver_dec13'
paired=import_module('106_validate_reference_margins').paired


def panels():
    for label,folder in fit.FOLDERS.items():
        truth=pd.read_parquet(DATA/folder/'truth.parquet')
        rows=[]
        for mid,y in truth.identity.items():
            path=fit.project.OUT/(mid+'.json')
            if not path.exists():
                continue
            r=json.loads(path.read_bytes())
            x=np.asarray([r['scores'][k] for k in fit.project.NAMES],float).T
            order=post.incumbent(x,None,'fused')[:8]
            keys=[Chem.MolToInchiKey(Chem.MolFromSmiles(r['smiles'][i]))[:14] for i in order]
            rank=next((j for j,i in enumerate(order,1) if r['keys'][i]==y),0)
            rows.append((mid,keys,rank))
        yield label,rows
    df=pd.read_parquet(Path('tools/_panel/main_candidates.parquet'))
    for name in ('structure_in_pool_no_reference','reference_in_other_libraries'):
        section=df.loc[df.scenario.eq(name) & df['rank'].le(8)].sort_values('rank')
        rows=[]
        for mid,g in section.groupby('molecule',observed=True):
            keys=g.candidate_key.tolist()
            rows.append((mid,keys,keys.index(mid)+1 if mid in keys else 0))
        yield name,rows


def votes(rows,links):
    anchors=Counter(keys[0] for _,keys,_ in rows if keys)
    freq=Counter(g for key in anchors for g in links[key])
    out=[]
    for mid,keys,rank in rows:
        own=set(links[keys[0]]) if keys else set()
        scores=[]
        for key in keys:
            # Eliminate both this query and any identical anchor elsewhere.
            shared=[freq[g]-int(g in own)-int(key in anchors and keys[0]!=key) for g in links[key]]
            scores.append(max(shared,default=0))
        out.append(scores)
    return out


def change(row,scores,first=False):
    n=len(scores)
    order=list(range(n))
    start=0 if first else 1
    if n>start+1:
        stop=3 if first else 8
        # Demand two independent votes and a two-vote advantage over the incumbent.
        best=max(order[start:stop],key=lambda i:scores[i])
        if scores[best]>=scores[start]+2:
            order.insert(start,order.pop(best))
    rank=row[2]
    return (order.index(rank-1)+1 if rank else 0),order!=list(range(n))


def main():
    RDLogger.DisableLog('rdApp.*')
    table=pd.read_parquet(OUT/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    table=table.loc[~table.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    by_key=table.groupby('ik14').genus.agg(frozenset).to_dict()
    rng=np.random.default_rng(261213)
    results={}
    for label,rows in panels():
        links={k:by_key.get(k,()) for _,keys,_ in rows for k in keys}
        anchors={keys[0] for _,keys,_ in rows if keys and links[keys[0]]}
        base=pd.Series([row[2] for row in rows])
        groups=defaultdict(list)
        for key in links:
            if links[key]:
                groups[len(links[key])].append(key)
        raw=votes(rows,links)
        degree=[[len(links[k]) for k in keys] for _,keys,_ in rows]
        result=dict(n=len(rows),known_anchors=len(anchors),truth_in_eight=int(base.gt(0).sum()))
        for first,mode in [(False,'tail'),(True,'lead')]:
            for source,values in [('genus',raw),('degree',degree)]:
                after,edits=zip(*(change(r,s,first) for r,s in zip(rows,values)))
                info=paired(base,pd.Series(after))
                info['edits']=sum(edits)
                result[source+'_'+mode]=info
        null=[[],[]]
        for _ in range(199):
            shuffle=links.copy()
            for keys in groups.values():
                for k,j in zip(keys,rng.permutation(len(keys))):
                    shuffle[k]=links[keys[j]]
            shuffled=votes(rows,shuffle)
            for j in (0,1):
                after=[change(r,s,j)[0] for r,s in zip(rows,shuffled)]
                null[j].append(np.mean([(1/b if b else 0)-(1/a if a else 0) for a,b in zip(base,after)]))
        for j,mode in enumerate(['tail','lead']):
            info=result['genus_'+mode]
            info['shuffle95']=np.quantile(null[j],[.025,.975]).tolist()
            print(label,mode,len(rows),len(anchors),info['edits'],info['wins'],info['losses'],
                  round(info['delta'],5),np.round(info['shuffle95'],5),
                  'degree',round(result['degree_'+mode]['delta'],5),flush=True)
        results[label]=result
    (OUT/'genus_replay.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
