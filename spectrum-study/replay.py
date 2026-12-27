"""Check the controlled estimates using only public counts. No spectra or network access."""
import csv,sys
from pathlib import Path
import numpy as np
from summarize import bootstrap,write

RESULTS=Path(__file__).resolve().parent/'results'
KEYS=['raw','corrected','pooled','order','constant','constant_adj']
def export():
    from summarize import controlled,SEEDS
    rows=[]
    for lab in 'AB':
        d=controlled(lab)
        for arm in ['neither','one','both']:
            scores=np.column_stack([np.mean([d[s][arm][k] for s in SEEDS],axis=0) for k in KEYS])
            assert np.allclose(np.rint(24*scores),24*scores)
            x,n=np.unique(np.rint(24*scores).astype(int),axis=0,return_counts=True)
            for y,c in zip(x,n):
                rows.append(dict(panel=lab,arm=arm,count=c,**dict(zip(KEYS,y))))
    write('controlled_counts',rows)

def replay():
    with (RESULTS/'controlled_counts.csv').open() as f:groups=list(csv.DictReader(f))
    with (RESULTS/'estimates.csv').open() as f:
        stats={(r['panel'],r['arm'],r['measure']):r for r in csv.DictReader(f)}
    for lab,n in [('A',4096),('B',2474)]:
        for arm in ['neither','one','both']:
            rows=[r for r in groups if r['panel']==lab and r['arm']==arm]
            counts=[int(r['count']) for r in rows]
            assert sum(counts)==n
            m=np.repeat([[int(r[k]) for k in KEYS] for r in rows],counts,axis=0)/24
            for k,avg in zip(KEYS,m.mean(0)):
                assert abs(avg-float(stats[lab,arm,k]['estimate']))<1e-10
            if arm=='neither':
                delta=m[:,1]-m[:,0]
                low,high=bootstrap(delta[:,None]).ravel()
                ref=stats[lab,arm,'change']
                assert abs(delta.mean()-float(ref['estimate']))<1e-10
                print(lab,'primary gain and replay interval (pp)',np.round(np.array([delta.mean(),low,high])*100,3))
    print('Verified all 36 controlled means from frequency counts')
if __name__=='__main__':
    if '--export' in sys.argv:export()
    replay()
