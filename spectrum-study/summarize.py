"""Formula-level estimates. Bootstraps condition on models, backgrounds and splits."""
import csv
import numpy as np
from study import CACHE,OUT,SEEDS,win

def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def values(r):
    # In a pair, always choosing the same candidate is counted as 1/2.
    a,b=r['score0'],r['score1']
    u,v=a-r['offset'],b-r['offset']
    locked=lambda x,y: ((x*y)>0).astype(float)
    assert np.allclose(win(u-v),r['order'])
    return dict(raw=r['raw'],corrected=r['adjusted'],change=r['adjusted']-r['raw'],
                pooled=r['global_center'],local_minus_pooled=r['adjusted']-r['global_center'],
                order=r['order'],constant=locked(a,b),constant_adj=locked(u,v),
                recover=((r['adjusted']>r['raw'])).astype(float),
                damage=((r['adjusted']<r['raw'])).astype(float))

def combine(x,y,which):
    return {k:np.where(which,x[k],y[k]) for k in x if k!='mask'}

def controlled(label):
    all_seeds={}
    for seed in SEEDS:
        r,s,t,u=[read(CACHE/f'{label}_{seed}_{i}.npz') for i in range(4)]
        both=r['mask'][::2]
        assert np.array_equal(both,r['mask'][1::2]) and (s['mask']!=r['mask']).all()
        assert (t['mask']!=u['mask']).all() and (t['mask'][::2]!=t['mask'][1::2]).all()
        seen=combine(r,s,both)
        absent=combine(s,r,both)
        x,y=values(seen),values(absent)
        one={k:(v+values(u)[k])/2 for k,v in values(t).items()}
        # Every query is scored once with its own structure exposed and once with its rival exposed.
        z=t['mask'][::2]
        for prefix in ['raw','adj']:
            one[prefix+'_own']=(np.where(z,t[prefix+'0'],t[prefix+'1'])+
                                np.where(z,u[prefix+'1'],u[prefix+'0']))/2
            one[prefix+'_rival']=(np.where(z,t[prefix+'1'],t[prefix+'0'])+
                                  np.where(z,u[prefix+'0'],u[prefix+'1']))/2
            one[prefix+'_preference']=(one[prefix+'_own']+1-one[prefix+'_rival'])/2
        dif={k:x[k]-y[k] for k in ['raw','corrected','order','change']}
        sc={k:np.where(absent['scaffold'],v,np.nan) for k,v in y.items()}
        all_seeds[seed]={'neither':y,'both':x,'one':one,'both_minus_neither':dif,'scaffold':sc}
    return all_seeds

def bootstrap(arr):
    # Resample whole formula vectors jointly across conditions by reusing the same index stream.
    n=len(arr)
    rng=np.random.default_rng(603)
    draws=[]
    for _ in range(100):
        ix=rng.integers(n,size=(100,n),dtype=np.int32)
        draws.append(arr[ix].mean(axis=1))
    return np.quantile(np.vstack(draws),[.025,.975],axis=0)

def write(name,table):
    with (OUT/(name+'.csv')).open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)

def main():
    rows=[]
    seeds=[]
    for label in 'AB':
        data=controlled(label)
        with np.load(CACHE/f'{label}.npz') as d:
            n=len(d['donors'])
        for condition in data[SEEDS[0]]:
            stack={}
            for key in data[SEEDS[0]][condition]:
                a=np.stack([data[s][condition][key] for s in SEEDS])
                for seed,v in zip(SEEDS,a):
                    seeds.append(dict(panel=label,arm=condition,measure=key,seed=seed,
                                  n=int(np.isfinite(v).sum()),estimate=np.nanmean(v)))
                stack[key]=a[:,np.isfinite(a).all(axis=0)].mean(axis=0)
            report(rows,label,condition,stack)
        extras=['cosine','transfer','fpnet','graphnet','ms1','contrastive_neither','contrastive_both']
        for name in extras:
            path=CACHE/f'{label}_{name}.npz'
            if path.exists():
                stats=read(path)
                if 'raw' in stats:stats=values(stats)
                assert all(len(x)==n for x in stats.values())
                report(rows,label,name,stats)
    write('estimates',rows)
    write('seeds',seeds)

def report(rows,label,condition,stats):
    mat=np.column_stack(list(stats.values()))
    assert np.isfinite(mat).all() and len(mat)
    lo,hi=bootstrap(mat)
    for i,(name,x) in enumerate(stats.items()):
        rows.append(dict(panel=label,arm=condition,measure=name,n=len(x),
                         estimate=x.mean(),lower=lo[i],upper=hi[i]))
    print(label,condition,len(mat),' '.join(f'{k}={100*x.mean():.2f}' for k,x in stats.items()
          if k in ('raw','corrected','order','change','pooled','raw_own','raw_rival','constant')),flush=True)

if __name__=='__main__':main()
