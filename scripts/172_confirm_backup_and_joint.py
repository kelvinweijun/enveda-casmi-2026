"""Check the previously packaged backup rule and the two joint database orders on fresh spectra."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from importlib import import_module
import json

import numpy as np
import pandas as pd
from rdkit import RDLogger

study=import_module('170_confirm_balanced_massbank')
backup=import_module('166_validate_outside_second')
joint=study.balanced.joint
from casmi.scoring_identity import connectivity

DEST=study.DEST/'joint'


def initialize():
    global pool
    RDLogger.DisableLog('rdApp.*')
    pool=set(pd.read_parquet(study.window.OUT/'pool_meta.parquet',columns=['key']).key)


def compute(mid):
    path=DEST/(mid+'.json')
    if path.exists():
        return
    parent=json.loads((study.DEST/'predictions'/(mid+'.json')).read_bytes())['parent']
    f=pd.read_parquet(study.DEST/'scores'/(mid+'.parquet'))
    db=f[f.origin.eq('database')].copy()
    leader=None
    if len(db):
        s=joint.normalized(db.fz.to_numpy(float))+.15*db.prior.to_numpy(float)
        for j in np.argsort(-s,kind='stable'):
            leader=connectivity(db.smiles.iat[j])
            if leader:
                break
    # When the leading unrestricted structure is outside, it also heads the excluded-pool list.
    external=leader if leader and leader not in pool else None
    second=backup.second(parent,[leader],external,0.,1)
    order=joint.rank(f,int(mid.split('_')[-1][:8],16))
    entries=dict(parent=parent,backup=second,combined=order['combined'],balanced=order['balanced'],
                 shuffled=order['shuffled'])
    path.with_suffix('.partial').write_text(json.dumps(entries)+'\n',encoding='utf8')
    path.with_suffix('.partial').replace(path)


def main():
    DEST.mkdir(exist_ok=True)
    _,masses=study.freeze()
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as workers:
        for i,req in enumerate(as_completed([workers.submit(compute,m) for m in masses]),1):
            req.result()
            if i%10==0:
                print(i,'confirmation lists ready',flush=True)
    df=pd.read_parquet(study.DEST/'ranks.parquet')
    for mid,answer in df.identity.items():
        data=json.loads((DEST/(mid+'.json')).read_bytes())
        for k,v in data.items():
            df.at[mid,k]=v.index(answer)+1 if answer in v else 0
            df.at[mid,k+'_edit']=int(v!=data['parent'])
    df.to_parquet(DEST/'ranks.parquet')
    stats={}
    for name,g in [('all',df),('inside',df[df.in_pool]),('outside',df[~df.in_pool]),*df.groupby('stratum')]:
        stats[name]={k:dict(**joint.replay.gate.paired(g.parent,g[k]),edits=int(g[k+'_edit'].sum())) for k in data}
        stats[name]['balanced_vs_combined']=joint.replay.gate.paired(g.combined,g.balanced)
        print(name,[(k,round(v['delta'],4),v['wins'],v['losses']) for k,v in stats[name].items()],flush=True)
    (DEST/'report.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
