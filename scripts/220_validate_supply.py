"""Use independent evidence of availability to compare same-formula runners."""
from importlib import import_module
import json
import pandas as pd
import numpy as np
from rdkit import RDLogger

bench=import_module('217_protected_runners')
parent=bench.parent
OUT=bench.OUT.parent/'availability'
FIELDS=['n_vendors','n_depositors','lpmid','lsid','lotus_refs','lmesh','lpatent','lsynonyms']
POLICIES=['vendor','deposit','literature','mesh','synonyms','lotus','joint','independent','contrast','excess']


def choice(forms,rows,mode):
    if len(forms)<3 or not forms[1] or rows[1] is None:
        return 1
    a,b,c,d,e,f,g,h=rows[1]
    for j in range(2,min(len(forms),8)):
        if not forms[j]==forms[1] or rows[j] is None:
            continue
        v,n,p,s,l,m,t,y=rows[j]
        vendors=v>=3*(a+1)
        depos=n>=2*(b+1)
        literature=p>=c+1.5
        mesh=m>0 and f==0
        synonyms=y>=h+1.5
        lotus=l>=3*(e+1)
        decisions=dict(vendor=vendors,deposit=depos,literature=literature,mesh=mesh,
                       synonyms=synonyms,lotus=lotus,joint=vendors and depos and p>=c,
                       independent=vendors and ((m>f and p>=c) or (l>e and p>c)),
                       contrast=(vendors or depos) and (literature or lotus) and (p>=c and l>=e),
                       excess=vendors and v*(b+1)>2*(a+1)*(n+1) and l>=e and p>=c)
        if decisions[mode]:
            return j
    return 1


def load_evidence(folder,pool_file,wanted):
    import numpy as np
    import pandas as pd
    keys=pd.read_parquet(pool_file,columns=['key']).key
    indices=np.flatnonzero(keys.isin(wanted))
    columns=[]
    for k in FIELDS:
        values=np.load(folder/('pool_'+k+'.npy'),mmap_mode='r',allow_pickle=False)
        if len(keys)!=len(values):
            raise ValueError('Pool and metadata are not aligned')
        columns.append(values[indices].astype(float))
    return dict(zip(keys.iloc[indices],zip(*columns)))


def main():
    RDLogger.DisableLog('rdApp.*')
    native=json.loads((parent.native.DEST/'inventory.json').read_bytes())
    stress=json.loads((bench.risk.stress.OUT/'inventory.json').read_bytes())
    flat=[]
    for panel,cases,links in bench.risk.cases():
        scored=parent.score(cases,links,.31)
        for mid,row in scored.items():
            forms,keys,y,r,_,name=cases[mid]
            lib=0 if panel=='mixed' else (stress if panel=='stress' else native)[mid]['library']
            o=row['order'][:8]
            flat.append(dict(mid=mid,source=name,panel=panel,base=row['before'],lib=lib,
                             forms=[forms[j] for j in o],keys=[keys[j] for j in o],
                             neural=[r['signal'][j] for j in o] if r is not None else []))
    (OUT/'input.json').write_text(json.dumps(flat))
    lookup=load_evidence(OUT,parent.DATA.parent/'outside_pool/pool_meta.parquet',{k for r in flat for k in r['keys']})
    rows=[]
    for r in flat:
        rec={k:r[k] for k in ['mid','source','panel','base']}
        for mode in POLICIES:
            j=choice(r['forms'],[lookup.get(k) for k in r['keys']],mode) if r['lib']<.8 else 1
            rec[mode+'_from']=j+1
            rec[mode]=({j+1:2,2:j+1}).get(r['base'],r['base'])
        rows.append(rec)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'ranks.csv',index=False)
    summary=[]
    for label,g in [*df.groupby('panel'),*df.loc[df.panel.isin(['mixed','stress'])].groupby('source')]:
        for mode in POLICIES:
            stats=parent.study.val.paired(g.base,g[mode])
            edits=int(g[mode+'_from'].gt(2).sum())
            summary.append(dict(group=label,mode=mode,edits=edits,**stats))
    table=pd.DataFrame(summary)
    table.to_csv(OUT/'summary.csv',index=False)
    table['wl']=[f'{x.edits}:{x.wins}/{x.losses}' for x in table.itertuples()]
    print(table.pivot(index='mode',columns='group',values='wl').to_string())


if __name__=='__main__':
    main()
