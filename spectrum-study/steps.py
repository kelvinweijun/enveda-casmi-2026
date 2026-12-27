"""Follow-up learning curves. Evaluate the same initialized trajectory at four fixed steps."""
from study import CACHE,OUT,SEEDS,split,binned,neural,predict,metrics,win
from summarize import combine,values,write,report
import numpy as np
import csv

STEPS=(72,168,480,768)

def trajectory(seed,mask,x,y,q,donors,cal):
    import torch
    torch.manual_seed(seed)
    m=neural()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    idx=torch.from_numpy(np.flatnonzero(mask))
    step=0
    scores={}
    while step<max(STEPS):
        for j in idx[torch.randperm(len(idx))].split(128):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(m(x[j]),y[j]).backward()
            opt.step()
            step+=1
            if step in STEPS:
                m.eval()
                r=metrics(predict(m,q),y.numpy(),donors)
                if cal is not None:
                    mean=predict(m,cal).mean(0,dtype='d')
                    off=(y[::2]-y[1::2]).numpy()@mean
                    r['cal']=(win(r['score0']-off)+win(off-r['score1']))/2
                scores[step]=r
                m.train()
            if step==max(STEPS):break
    return scores

def series(label):
    import torch
    public=label in 'CD'
    with np.load(CACHE/(('public_' if public else '')+label+'.npz')) as d:
        nb=d['donors']
        cal=torch.from_numpy(d['cal']) if public else None
        x=torch.from_numpy(d['x'] if public else binned(d,'t'))
        q=torch.from_numpy(d['q'] if public else binned(d,'q'))
        y=torch.from_numpy(d['fp'].astype('f'))
    per_step={step:[] for step in STEPS}
    for seed in SEEDS:
        masks=split(len(nb),seed)[:2]
        runs=[trajectory(seed,mask,x,y,q,nb,cal) for mask in masks]
        for step in STEPS:
            r=combine(runs[0][step],runs[1][step],~masks[0][::2])
            v=values(r)
            stats={k:v[k] for k in ['raw','corrected','pooled','change','order','constant']}
            if public:stats.update(calibration=r['cal'],calibration_gain=r['cal']-r['raw'])
            per_step[step].append(stats)
        print(label,seed,'done',flush=True)
    means={s:{k:np.mean([r[k] for r in rs],axis=0) for k in rs[0]} for s,rs in per_step.items()}
    original=24*((len(nb)+127)//128)
    ref='open_replication' if public else 'estimates'
    with open(OUT/f'{ref}.csv') as f:
        old={r['measure']:float(r['estimate']) for r in csv.DictReader(f) if r['panel']==label and
             r['arm'] in ['neither','public_replication']}
    for k,v in means[original].items():assert abs(old[k]-v.mean())<1e-6,(k,old[k],v.mean())
    table=[]
    for s,m in means.items():
        report(table,label,str(s),m)
    report(table,label,'late_minus_early',{k:x-means[72][k] for k,x in means[768].items()})
    write(f'curve_{label}',table)
    np.savez_compressed(OUT/f'curve_{label}.npz',**{f'{s}_{k}':v for s,m in means.items() for k,v in m.items()})

if __name__=='__main__':
    import torch,sys
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for panel in sys.argv[1:] or 'CDAB':series(panel)
