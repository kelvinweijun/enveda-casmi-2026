"""Frozen retrieval comparison. Publish counts of decision patterns, not spectra or margins."""
import argparse,csv,hashlib,json
import numpy as np
from study import CACHE,OUT,SEEDS,win
from summarize import controlled,report,write

KEYS=['raw','corrected','order','constant','constant_adj']
METHODS=['mlp','mist','ice']
def finite(m):
    if m.ndim!=2 or m.shape[1]!=18:raise ValueError('Expected two targets and 16 donors')
    return np.isfinite(m).all(1)

def evaluate(m):
    assert finite(m).all()
    a,b=m[:,:2].T
    c=m[:,2:].mean(1)
    return dict(raw=(win(a)+win(-b))/2,corrected=(win(a-c)+win(c-b))/2,order=win(a-b),
                constant=((a*b)>0).astype(float),constant_adj=(((a-c)*(b-c))>0).astype(float))

def compress(panel,flag,methods):
    names=[model+'_'+key for model in METHODS for key in KEYS]
    matrix=np.column_stack([methods[model][key] for model in METHODS for key in KEYS])
    assert np.isfinite(matrix).all() and np.allclose(np.rint(12*matrix),12*matrix)
    # Quarter credit for ties on one of two queries and three MLP seeds.
    distinct,n=np.unique(np.column_stack([flag, np.rint(matrix*12).astype(int)]),axis=0,return_counts=True)
    return [dict(panel=panel,overlap=x[0],count=k,**dict(zip(names,x[1:]))) for x,k in zip(distinct,n)]

def collect(source,limit=None):
    frequencies,coverage=[],{}
    standalone=[]
    for lab in 'AB':
        ov=np.load(CACHE/f'{lab}_overlap.npy')
        count=len(ov)
        good=np.ones(count,bool)
        m={}
        stats=coverage[lab]={'total':count,'source':source,'ice_planned':min(limit or count,count)}
        for model in METHODS[1:]:
            path=(CACHE/f'{lab}_{model}_cpu.npy') if source=='cpu' or model=='mist' else (CACHE/'gpu-v2'/f'{lab}_{model}.npy')
            x=m[model]=np.load(path)
            if model=='ice' and limit:
                x[limit:]=np.nan
            valid=finite(x)
            assert x.shape[0]==count
            stats[model]=dict(own=int(np.isfinite(x[:,:2]).all(1).sum()),complete=int(valid.sum()),
                              sha256=hashlib.sha256(x[:stats['ice_planned'] if model=='ice' else count].astype('<f8').tobytes()).hexdigest())
            if model=='mist':
                z=evaluate(x[valid])
                a=np.column_stack([ov[valid],*[np.rint(4*z[k]).astype(int) for k in KEYS]])
                patterns,n=np.unique(a,axis=0,return_counts=True)
                standalone.extend(dict(panel=lab,overlap=t[0],count=c,**dict(zip(KEYS,t[1:]))) for t,c in zip(patterns,n))
            good &= valid
        stats['common']=int(good.sum())
        stats['common_screened']=int((good&(ov==0)).sum())
        assert stats['common_screened']>0
        z=controlled(lab)
        methods={'mlp':{k:np.mean([z[s]['neither'][k][good] for s in SEEDS],axis=0) for k in KEYS}}
        methods.update({model:evaluate(x[good]) for model,x in m.items()})
        frequencies.extend(compress(lab,ov[good],methods))
    write('decision_counts',frequencies)
    write('mist_counts',standalone)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    print(coverage,flush=True)

def replay():
    rows=[]
    with (OUT/'mist_counts.csv').open() as f:mist=list(csv.DictReader(f))
    for lab in 'AB':
        for clean in (False,True):
            t=[r for r in mist if r['panel']==lab and (not clean or int(r['overlap'])==0)]
            stat={k:np.repeat([int(r[k]) for r in t],[int(r['count']) for r in t])/4 for k in KEYS}
            stat['change']=stat['corrected']-stat['raw']
            report(rows,lab,'all_screened_mist' if clean else 'all_mist',stat)
    with (OUT/'decision_counts.csv').open() as f:freq=list(csv.DictReader(f))
    coverage=json.loads((OUT/'coverage.json').read_bytes())
    for lab in 'AB':
        for sub in ['common','common_screened']:
            counts=[r for r in freq if r['panel']==lab and (sub=='common' or int(r['overlap'])==0)]
            n=[int(r['count']) for r in counts]
            assert sum(n)==coverage[lab][sub]
            blocks={}
            for model in METHODS:
                stat={k:np.repeat([int(r[model+'_'+k]) for r in counts],n)/12. for k in KEYS}
                stat.update(change=stat['corrected']-stat['raw'])
                blocks[model]=stat
                report(rows,lab,sub+'_'+model,stat)
            for a,b in [('mist','mlp'),('ice','mlp'),('ice','mist'),('mist','ice')]:
                report(rows,lab,sub+'_'+a+'_minus_'+b,{k:blocks[a][k]-blocks[b][k] for k in blocks[a]})
    write('frozen',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect',choices=['cpu','kaggle'],help='build counts from inference output first')
    p.add_argument('--ice-limit',type=int,help='Hash-order prefix for the exploratory ICEBERG sample')
    args=p.parse_args()
    if args.collect:collect(args.collect,args.ice_limit)
    replay()
