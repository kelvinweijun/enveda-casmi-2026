"""Replay the database gates on external spectra. The main pool is FPNet-only and treated as weak."""
from importlib import import_module
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

window=import_module('162_score_external_windows')
gate=import_module('130_validate_calibrated_pubchem_channel')
winner=import_module('158_validate_outside_winner').outside_winner
DEST=window.OUT/'external_replay'
MODELS=['A','B','fold0']


def promote(order,key,slot):
    if not key or key in order[:slot]:
        return order
    result=[v for v in order if v!=key]
    result.insert(slot-1,key)
    return result[:25]


def predict(frame,pool):
    main=frame.loc[frame.origin.eq('pool')].sort_values('fz',ascending=False,kind='stable')
    db=frame.loc[frame.origin.eq('database')].copy().reset_index(drop=True)
    base=main.key.drop_duplicates().tolist()[:25]
    peak=main.fz.max() if base else -np.inf
    candidates=pd.DataFrame(dict(candidate_key=base,lib_max=0.))
    def normalized(v):
        return (v-v.mean())/(v.std(ddof=0)+1.e-9)
    db['z']=normalized(db.fz)
    db['S']=db.z+.15*db.prior
    db['stable']=normalized(db.fz-.5*db[MODELS].std(axis=1,ddof=0))+.15*db.prior
    db['capped']=normalized(db.fz)+db.docs
    def top(column,n=1,exclude=False):
        out={}
        for j in np.argsort(-db[column].to_numpy(),kind='stable'):
            key=connectivity(db.smiles.iat[j])
            if key and key not in out and (not exclude or key not in pool):
                out[key]=int(j)
                if len(out)==n:
                    break
        return out
    spec=top('fz',1,True)
    raw=db.fz.iloc[next(iter(spec.values()))] if spec else -np.inf
    def merge(method):
        ranked=top(method,25,True)
        if not ranked or not base:
            return base or list(ranked),list(ranked)
        g=db.iloc[list(ranked.values())].copy()
        g['identity']=list(ranked)
        g['S']=g[method]
        g['pop']=g.prior
        g['fpnet_score']=g.fz
        return gate.merge(candidates,g,peak,raw,'control'),list(ranked)
    parent,outside=merge('S')
    library=list(top('S',3))
    docs=list(top('docs',3))
    outsider=outside[0] if outside else None
    dual=winner(parent,library,docs,outsider,0.,1)
    votes=[top(k,3) for k in MODELS]
    def beats_all(key,depth):
        return bool(key and all(key in list(v)[:depth] and
            (not base or db[k].iat[v[key]]>main[k].max()) for k,v in zip(MODELS,votes)))
    raw_key=next(iter(spec),None)
    unanimous=raw_key if beats_all(raw_key,1) else None
    corroborated=outsider if beats_all(outsider,3) else None
    orders=dict(pool_only=base,parent=parent,dual=dual,
                unanimous=promote(parent,unanimous,1),second=promote(parent,unanimous,2),
                corroborated=promote(parent,corroborated,1),stable=merge('stable')[0],
                capped=merge('capped')[0],raw=merge('z')[0])
    for order in orders.values():
        assert len(set(order))==len(order)<=25
    return dict(orders=orders,outside=outside,library=library,documentation=docs,
                model_votes=[list(v) for v in votes],raw_key=raw_key)


def grade(saved,pool,queries):
    truth=pd.concat([pd.read_parquet(window.DATA/folder/'truth.parquet') for folder in
                     ('external_structure_benchmark','massbank_external_panel')])
    results=[]
    for source,mid,mass in queries:
        answer=truth.at[mid,'identity']
        r=saved[mid]
        orders=r['orders']
        row=dict(source=source,molecule_id=mid,in_pool=answer in pool,identity=answer,
                 outside25=answer in r['outside'],stratum=truth.at[mid,'stratum'])
        folder='full_pubchem/external' if source=='GNPS' else 'pubchem_confirmation/windows'
        data=pd.read_parquet(window.DATA/folder/(mid+'.parquet'),columns=['mass'])
        keys=pd.read_parquet(window.OUT/'priors'/(mid+'.parquet'),columns=['inchikey14'])
        if len(keys)!=len(data) or not data.index.equals(keys.index):
            raise ValueError('Raw database identifiers are not aligned')
        data=data.join(keys)
        data=data.loc[data.inchikey14.eq(answer)]
        row['wide_key']=bool(len(data))
        row['window_key']=bool(data.mass.sub(mass).abs().le(mass*1.e-5).any())
        scored=pd.read_parquet(window.SCORES/(mid+'.parquet'),columns=['inchikey14','origin','key'])
        row['short_key']=bool(scored.inchikey14.eq(answer).any())
        row['pool_window']=bool(scored.key.eq(answer).any())
        for name,order in orders.items():
            row[name]=order.index(answer)+1 if answer in order else 0
            row[name+'_edit']=order!=orders['parent']
        results.append(row)
    df=pd.DataFrame(results)
    df.to_parquet(DEST/'ranks.parquet',index=False)
    summary={}
    for label,group in [('all',df),('outside',df[~df.in_pool]),('inside',df[df.in_pool]),
                       *df.groupby('source'),*((k+'_outside',g) for k,g in df[~df.in_pool].groupby('source'))]:
        if group.empty:
            continue
        counts={k:int(group[k].sum()) for k in ['wide_key','window_key','short_key','outside25','pool_window']}
        metric={k:dict(**gate.paired(group.parent,group[k]),edits=int(group[k+'_edit'].sum())) for k in orders}
        summary[label]=dict(counts=counts,metrics=metric)
        print(label,len(group),counts,[(k,round(v['mrr'],4),v['wins'],v['losses'],v['edits']) for k,v in metric.items()])
    (DEST/'report.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')


def initialize():
    global pool
    RDLogger.DisableLog('rdApp.*')
    pool=set(pd.read_parquet(window.OUT/'pool_meta.parquet',columns=['key']).key)


def precache(mid):
    path=DEST/(mid+'.json')
    if not path.exists():
        pred=predict(pd.read_parquet(window.SCORES/(mid+'.parquet')),pool)
        tmp=path.with_suffix('.worker')
        tmp.write_text(json.dumps(pred)+'\n',encoding='utf8')
        if path.exists() and json.loads(path.read_bytes())!=pred:
            raise ValueError('Inconsistent independent rankings for '+mid)
        tmp.replace(path)


def main():
    initialize()
    DEST.mkdir(exist_ok=True)
    queries=list(window.inputs())
    if '--parallel' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=3,initializer=initialize) as executor:
            jobs=[executor.submit(precache,mid) for _,mid,_ in reversed(queries)
                  if not (DEST/(mid+'.json')).exists() and (window.SCORES/(mid+'.parquet')).exists()]
            for i,job in enumerate(as_completed(jobs),1):
                job.result()
                if i%5==0:
                    print('Additional windows',i,flush=True)
    saved={}
    for source,mid,mass in queries:
        path=DEST/(mid+'.json')
        if not path.exists():
            if not (window.SCORES/(mid+'.parquet')).exists():
                continue
            pred=predict(pd.read_parquet(window.SCORES/(mid+'.parquet')),pool)
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(pred)+'\n',encoding='utf8')
            tmp.replace(path)
        saved[mid]=json.loads(path.read_bytes())
        if len(saved)%16==0:
            print('Frozen lists',len(saved),flush=True)
    if len(saved)==len(queries):
        grade(saved,pool,queries)
    else:
        print('Waiting for',len(queries)-len(saved),'windows. Rerun to grade.')


if __name__=='__main__':
    main()
