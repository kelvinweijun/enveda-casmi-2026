"""Export anonymized formula scores, validate splits and provide a lightweight replay."""
import csv,gzip,sys,hashlib,math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
METRICS=('raw','corrected','pooled','order','constant','constant_adj')

def export():
    from study import CACHE,split,SEEDS
    from summarize import controlled
    pilot=set((ROOT/'excluded.sha256').read_text().splitlines())
    prior=set()
    seen=set()
    with gzip.open(OUT/'pair_scores.csv.gz','wt',newline='') as h:
        wr=csv.writer(h)
        wr.writerow(['panel','pair','block','seed','arm',*METRICS])
        for label in 'AB':
            with np.load(CACHE/(label+'.npz')) as d:
                f=d['formula']
                assert (f[::2]==f[1::2]).all() and len(set(f))*2==len(f)
                assert len(set(d['key']))==len(f)
                assert not set(d['key'])&seen and not prior.intersection(f)
                assert not any(hashlib.sha256(k.encode()).hexdigest() in pilot for k in d['key'])
                seen.update(d['key'])
                prior.update(f)
                assert not set(d['qrow'])&set(d['trow'])
                donors=d['donors']
                m=d['mass']
                assert not np.any(donors==np.arange(len(m))[:,None])
                assert (abs(m[donors]/m[:,None]-1)<=.1).all()
                assert all(len(set(row))==8 for row in donors)
                for seed in SEEDS:
                    for i,expect in enumerate(split(len(m),seed)):
                        with np.load(CACHE/f'{label}_{seed}_{i}.npz') as r:
                            assert np.array_equal(r['mask'],expect) and expect.sum()==len(m)
                            assert np.allclose(r['raw'],(r['raw0']+r['raw1'])/2)
                            assert np.allclose(r['adjusted'],(r['adj0']+r['adj1'])/2)
            for seed,arms in controlled(label).items():
                for arm in ('neither','both','one'):
                    for i,vals in enumerate(zip(*(arms[arm][k] for k in METRICS))):
                        wr.writerow([label,i,int(m[i]//25),seed,arm,*vals])
    print('Verified panels, splits and donors',len(prior),'formulas',len(seen),'structures')

def replay():
    with gzip.open(OUT/'pair_scores.csv.gz','rt') as h:
        rows=list(csv.DictReader(h))
    with open(OUT/'estimates.csv') as h:
        table={(r['panel'],r['arm'],r['measure']):r for r in csv.DictReader(h)}
    results=[]
    for panel,n in [('A',4096),('B',2474)]:
        for arm in ['neither','one','both']:
            chosen=[r for r in rows if r['panel']==panel and r['arm']==arm]
            assert len(chosen)==3*n and len({(r['seed'],r['pair']) for r in chosen})==3*n
            for k in METRICS:
                mean=sum(float(r[k]) for r in chosen)/len(chosen)
                assert math.isclose(mean,float(table[panel,arm,k]['estimate']),abs_tol=1e-12)
            if arm!='neither':continue
            a=np.zeros(n)
            b=np.zeros(n,dtype=int)
            for r in chosen:
                i=int(r['pair'])
                a[i]+=(float(r['corrected'])-float(r['raw']))/3
                b[i]=int(r['block'])
            rng=np.random.default_rng(603)
            boot=np.concatenate([a[rng.integers(n,size=(100,n),dtype=np.int32)].mean(1) for _ in range(100)])
            lo,hi=np.quantile(boot,[.025,.975])
            assert np.allclose([a.mean(),lo,hi],[float(table[panel,arm,'change'][k]) for k in ['estimate','lower','upper']])
            # Sensitivity to the reuse of local donors. Keep adjacent formulas together.
            _,idx=np.unique(b,return_inverse=True)
            sizes=np.bincount(idx)
            sums=np.bincount(idx,weights=a)
            draw=np.random.default_rng(603).integers(len(sizes),size=(10000,len(sizes)))
            l,h=np.quantile(sums[draw].sum(1)/sizes[draw].sum(1),[.025,.975])
            results.append([panel,len(sizes),a.mean(),lo,hi,l,h])
            print(panel,'gain, formula interval, block interval (pp)',np.round(100*np.array([a.mean(),lo,hi,l,h]),3))
    if '--export' in sys.argv:
        with (OUT/'sensitivity.csv').open('w',newline='') as h:
            writer=csv.writer(h)
            writer.writerow(['panel','blocks','gain','lower','upper','block_lower','block_upper'])
            writer.writerows(results)

if __name__=='__main__':
    if '--export' in sys.argv:export()
    replay()
