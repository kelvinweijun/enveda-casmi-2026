"""Evaluate database insertions including the cost of shifting existing hits down the list."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'analog_research'
DAY=DATA/'silver_dec14'
OUT=DAY/'cross_source'
if '--raw-check' in sys.argv:
    OUT=OUT/'raw_check'


def inserted(rank,position,count,offset):
    if offset:
        assert not rank
        return position+offset-1
    if rank<position:
        return rank
    return rank+count if rank+count<=25 else 0


def rr(pos):
    return 1./pos if pos else 0.


def main():
    records=[]
    order={x['mid']:x['base'] for x in json.loads((DAY/'availability/input.json').read_bytes()) if x['panel']=='mixed'}
    audit=pd.read_csv(DAY/'recall/audit.csv').set_index('mid')
    for row in json.loads((OUT/'proposals.json').read_bytes()):
        mid=row['mid']
        a=audit.loc[mid]
        rank=order[mid]
        assert bool(rank)==bool(a.new_rank)
        missing=row['missing']
        assert len(set(missing))==len(missing)==5
        for slot,count in [(5,1),(12,1),(12,3),(21,5),(25,1)]:
            choices=missing[:count]
            offset=choices.index(a.identity)+1 if a.identity in choices else 0
            changed=inserted(rank,slot,count,offset)
            delta=rr(changed)-rr(rank)
            records.append(dict(mid=mid,source=a.source,method=row['method'],slot=slot,count=count,
                                before=rank,after=changed,win=delta>0,loss=delta<0,delta=delta))
    d=pd.DataFrame(records)
    d.to_csv(OUT/'insertion.csv',index=False)
    rng=np.random.default_rng(261214)
    rows=[]
    for (m,slot,k),g in d.groupby(['method','slot','count']):
        assert g.mid.nunique()==len(g)==158
        boot=rng.choice(g.delta.to_numpy(),(10000,len(g))).mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        by_source=g.groupby('source').delta.mean().to_dict()
        rows.append(dict(method=m,slot=slot,k=k,wins=g.win.sum(),losses=g.loss.sum(),
                         delta=g.delta.mean(),lo=lo,hi=hi,**by_source))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'slot_summary.csv',index=False)
    print(s.round(5).to_string(index=False))


if __name__=='__main__':
    main()
