"""Crosswalk CASMI and the public MassSpecGym releases by connectivity, without fitting."""
from collections import Counter,defaultdict
from fetch import stream,TABLE,CACHE
import csv,json,hashlib
import numpy as np

V1=('MassSpecGym.tsv',262334768,'0c9cc50450def3f0d4fe2dc09dea1105fc15e635db8c6656bc3e3be37a3bcd95')
OUT=CACHE.parent/'results'

def records(spec):
    rest=b''
    for b in stream(spec):
        *rows,rest=(rest+b).split(b'\n')
        for row in rows:
            fields=row.rstrip(b'\r').split(b'\t')
            if fields[0]==b'identifier':continue
            assert len(fields)==14
            yield fields
    if rest:yield rest.rstrip(b'\r').split(b'\t')

def main():
    in_fit=set()
    summary={}
    for version,spec in zip(['v1','v1.5'],[V1,TABLE]):
        folds=defaultdict(set)
        settings=Counter()
        eligible=defaultdict(set)
        for r in records(spec):
            key=r[4].decode()[:14]
            fold=r[12].decode()
            folds[fold].add(key)
            if r[9]==b'[M+H]+' and r[1].count(b',')>=4:
                settings[(r[10],r[11])]+=1
                eligible[r[10],r[11],r[5],fold].add(key)
        stats=Counter((a,b,c) for (a,b,_,c),ks in eligible.items() if len(ks)>=2)
        print(version,'eligible pairs',stats.most_common(12),flush=True)
        assert set(folds) in [{'train','val','test'},{'train','validation','test'}]
        in_fit.update(set.union(*(v for k,v in folds.items() if k!='test')))
        summary[version]={k:len(v) for k,v in folds.items()}
        for label in 'AB':
            with np.load(CACHE/f'{label}.npz') as d:
                flag=np.array([k in in_fit for k in d['key']]).reshape(-1,2).sum(axis=1)
                summary[version][label]=np.bincount(flag,minlength=3).tolist()
                np.save(CACHE/f'{label}_overlap.npy',flag)
    print(summary,flush=True)
    (OUT/'fold_overlap.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
