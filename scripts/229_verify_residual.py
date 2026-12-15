"""Verify the three new fingerprint-size proposals only where a rescue is possible.

Queries already hit are charged three positions if applicable, independent of the proposals.
"""
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
from rdkit import RDLogger
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

model=import_module('224_cross_source_search')
OUT=model.OUT


def verify(args):
    mid,source,identity=args
    from types import SimpleNamespace
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=1):
        f,_,controls=model.read(SimpleNamespace(mid=mid,source=source))
    seen=set(json.loads((model.DATA/'neural_replay/full'/(mid+'.json')).read_bytes())['keys'])
    assert identity not in seen
    picks=[]
    for j in np.argsort(-controls['residual'],kind='stable'):
        key=model.connectivity(f.smiles.iat[j])
        if key and key not in seen:
            picks.append(key)
            seen.add(key)
            if len(picks)==3:
                break
    assert len(picks)==3
    return dict(mid=mid,source=source,picks=picks,rank=12+picks.index(identity) if identity in picks else 0)


def main():
    audit=pd.read_csv(model.DAY/'recall/audit.csv')
    tasks=[(r.mid,r.source,r.identity) for r in audit.itertuples() if not r.in_pool and not r.new_rank]
    assert len(tasks)==70
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=[]
        for r in pool.map(verify,tasks):
            data.append(r)
            if len(data)%10==0:
                print(len(data),flush=True)
    (OUT/'verified_tail.json').write_text(json.dumps(data))
    print([(r['mid'],r['rank']) for r in data if r['rank']])


if __name__=='__main__':
    main()
