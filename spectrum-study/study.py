"""Fit two complementary splits and two one-sided splits per seed per source."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='3'
import numpy as np

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
OUT=ROOT/'results'
SEEDS=(19,43,71)

def binned(d,role):
    # Product ion and neutral loss channels. Use nominal 1 Da bins, no precursor feature.
    x=np.zeros((len(d['key']),2000),dtype='f')
    mz,it,prec=d[role+'mz'],d[role+'it'],d[role+'prec']
    j=0
    for i,n in enumerate(d[role+'len']):
        m,v=mz[j:j+n],it[j:j+n]
        j+=n
        keep=(m>0)&(m<prec[i]-1.5)&(v>0)
        fr=np.rint(m[keep]).astype(int)
        loss=np.rint(prec[i]-m[keep]).astype(int)
        val=np.sqrt(v[keep])
        np.add.at(x[i],fr,val)
        np.add.at(x[i],loss+1000,val)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
    return x

def win(v):
    return (1.+np.sign(v))*0.5

def metrics(z,cand,donors):
    """Positive margins support member 0. Donor offset shared across both queries."""
    count=len(donors)
    assert len(z)==len(cand)==count*2 and z.shape[1]==cand.shape[1]
    assert np.isfinite(z).all()
    diff=cand[::2].astype('f')-cand[1::2].astype('f')
    a=z.reshape(count,2,-1)
    # Double precision accumulation prevents a near tie from depending on chunk size.
    dot=lambda x,y:np.einsum('ij,ij->i',x,y,dtype='d')
    margins=np.stack([dot(diff,v) for v in (a[:,0],a[:,1])],axis=1)
    mean=a.mean(axis=1,dtype='d')
    local=np.mean([dot(diff,mean[donors[:,j]]) for j in range(donors.shape[1])],axis=0)
    # Leave both targets out of the pooled background.
    glob=dot(diff,(mean.sum(0)-mean)/(count-1))
    m0,m1=margins.T
    raw0,raw1=win(m0),win(-m1)
    adj0,adj1=win(m0-local),win(local-m1)
    return dict(raw=(raw0+raw1)/2, adjusted=(adj0+adj1)/2,
                global_center=(win(m0-glob)+win(glob-m1))/2, order=win(m0-m1),
                raw0=raw0,raw1=raw1,adj0=adj0,adj1=adj1,
                score0=m0,score1=m1,offset=local)

def split(n,seed):
    assert n%2==0
    rng=np.random.default_rng(seed)
    half=rng.permutation(n)<n//2
    left=rng.integers(0,2,n).astype(bool)
    both=np.repeat(half,2)
    one=np.column_stack([left,~left]).ravel()
    return [both,~both,one,~one]

def neural():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(2000,128),torch.nn.GELU(),torch.nn.Linear(128,1024))

def fit(x,y,mask,seed,pairwise=False):
    import torch
    torch.manual_seed(seed)
    model=neural()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    inds=torch.from_numpy(np.flatnonzero(mask))
    for epoch in range(24):
        for batch in inds[torch.randperm(len(inds))].split(128):
            pred=model(x[batch])
            loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,y[batch])
            if pairwise:
                assert np.all(mask[batch.numpy()^1])
                delta=y[batch]-y[batch^1]
                signed=(pred*delta).sum(1)/delta.abs().sum(1).clamp(min=1).sqrt()
                loss=loss+0.25*torch.nn.functional.softplus(0.5-signed).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model

def predict(model,q):
    import torch
    with torch.inference_mode():
        return np.vstack([model(a).numpy() for a in q.split(256)])

def run(label):
    import torch,time
    from safetensors.torch import save_file
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    with np.load(CACHE/(label+'.npz'),allow_pickle=False) as d:
        fp=d['fp']
        donors=d['donors']
        sc=d['scaffold']
        train=torch.from_numpy(binned(d,'t'))
        query=torch.from_numpy(binned(d,'q'))
    print(label,'empty rows train/query',int((train.sum(1)==0).sum()),int((query.sum(1)==0).sum()),flush=True)
    target=torch.from_numpy(fp.astype('f'))
    for seed in SEEDS:
        start=time.time()
        for j,mask in enumerate(split(len(donors),seed)):
            name=f'{label}_{seed}_{j}'
            model=fit(train,target,mask,seed)
            save_file(model.state_dict(),str(CACHE/(name+'.safetensors')))
            z=predict(model,query)
            r=metrics(z,fp,donors)
            seen=set(sc[mask])|{''}
            scaffold=np.array([s not in seen for s in sc]).reshape(-1,2).all(1)
            np.savez_compressed(CACHE/(name+'.npz'),**r,scaffold=scaffold,mask=mask)
            print(name,'seconds elapsed',round(time.time()-start,1),flush=True)
            del z

if __name__=='__main__':
    import sys
    for label in sys.argv[1:] or ('A','B'):run(label)
