"""Exploratory comparators specified after seeing the two primary point estimates."""
from study import CACHE,SEEDS,OUT,neural,binned,predict,split,win
from summarize import report,write
import numpy as np

def evaluate(label):
    import torch
    from safetensors.torch import load_file
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    with np.load(CACHE/(label+'.npz')) as d:
        fp=d['fp'].astype('f')
        q=torch.from_numpy(binned(d,'q'))
        t=torch.from_numpy(binned(d,'t'))
        nb=d['donors']
        mz=d['qprec']
        mass=np.array([CalcExactMolWt(Chem.MolFromSmiles(s))+1.00727647 for s in d['smiles']])
    bits=fp.sum(1)
    assert np.all(bits>0)
    windows=[np.flatnonzero(abs(mass-m)<=.5) for m in mz]
    assert all(i in w and (i^1) in w for i,w in enumerate(windows))
    print(label,'window min, median, mean, max',min(map(len,windows)),np.median(list(map(len,windows))),
          np.mean(list(map(len,windows))),max(map(len,windows)),flush=True)
    group=len(nb)
    seeds=[]
    for seed in SEEDS:
        result={}
        ranks=np.zeros((len(fp),3),dtype='f')
        for i,mask in enumerate(split(group,seed)[:2]):
            model=neural()
            model.load_state_dict(load_file(str(CACHE/f'{label}_{seed}_{i}.safetensors')))
            z=predict(model.eval(),q)
            # Mean logit vector from training spectra only. Independent of query mix.
            bias=predict(model,t[mask]).mean(0,dtype='d')
            freq=fp[mask].sum(0,dtype='d')
            prior=np.log((freq+.5)/(mask.sum()-freq+.5))
            def dot(x,y):return np.einsum('ij,ij->i',x,y,dtype='d')
            pairdiff=fp[::2]-fp[1::2]
            prob=1/(1+np.exp(-np.clip(z,-60,60)))
            means=z.reshape(group,2,-1).mean(1,dtype='d')
            local=np.mean([means[nb[:,j]] for j in range(8)],axis=0)
            prob_sum=prob.sum(1)
            def ratio(shift):
                ix=np.arange(len(fp))^shift
                numer=dot(prob,fp[ix])
                return numer/(prob_sum+bits[ix]-numer)
            def ba(scores):
                return (win(scores[0])+win(-scores[1]))/2
            def score(feats,base=0,diff=pairdiff):
                return ba([dot(feats[j::2]-base,diff) for j in (0,1)])
            per_bit=fp/bits[:,None]
            raw=score(z)
            # Correct-credit convention, not a signed margin, for Tanimoto.
            local_acc=score(z,local)
            train_acc=score(z,bias)
            ref=np.load(CACHE/f'{label}_{seed}_{i}.npz')
            assert np.allclose(local_acc,ref['adjusted']) and np.allclose(raw,ref['raw'])
            is_smaller=bits[::2]<bits[1::2]
            pref0=(ref['raw0']+1-ref['raw1'])/2
            item=dict(raw=raw,local=local_acc,training_mean=train_acc,prevalence=score(z,prior),
                      zero_input=score(z,predict(model,torch.zeros(1,2000))[0]),
                      count_normalized=score(z,diff=per_bit[::2]-per_bit[1::2]),
                      tanimoto=win(ratio(0)-ratio(1)).reshape(group,2).mean(1),
                      favor_smaller=np.where(is_smaller,pref0,1-pref0))
            for k,a in item.items():result.setdefault(k,np.zeros(group))[~mask[::2]]=a[~mask[::2]]
            # Fixed known candidate set, separate spectrum-level rankings. Break ties by mean rank.
            for row in np.flatnonzero(~mask):
                ids=windows[row]
                vec=z[row].astype('d')
                scores=np.einsum('ij,kj->ik',fp[ids],np.stack([vec,vec-local[row//2],vec-bias]))
                true=scores[ids==row]
                ranks[row]=1+(scores>true).sum(0)+.5*((scores==true).sum(0)-1)
        for j,name in enumerate(['raw','local','training_mean']):
            result['window_top1_'+name]=(ranks[:,j]==1).reshape(-1,2).mean(1)
            result['window_mrr_'+name]=(1/ranks[:,j]).reshape(-1,2).mean(1)
        seeds.append(result)
    data={k:np.mean([s[k] for s in seeds],axis=0) for k in seeds[0]}
    summary=[]
    smaller=data.pop('favor_smaller')[bits[::2]!=bits[1::2]]
    for k in ('training_mean','prevalence','count_normalized','tanimoto','zero_input'):
        data['local_minus_'+k]=data['local']-data[k]
    data['window_mrr_gain']=data['window_mrr_local']-data['window_mrr_raw']
    report(summary,label,'additional',data)
    report(summary,label,'unequal_bit_count',dict(favor_smaller=smaller))
    write(label+'_comparisons',summary)

if __name__=='__main__':
    import torch
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for s in 'AB':evaluate(s)
