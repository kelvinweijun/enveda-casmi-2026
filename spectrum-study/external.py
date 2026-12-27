"""Evaluate held-out MassSpecGym queries without any refit, on full supplied formula lists."""
import gzip,json,hashlib,sys
from collections import Counter
from study import ROOT,CACHE,OUT,binned,neural,predict,split,SEEDS
from summarize import report,write
import numpy as np

def sha(k):return hashlib.sha256(k.encode()).hexdigest()

def select(pools):
    exclude=set((ROOT/'excluded.sha256').read_text().split())
    formulas=set()
    for src in 'AB':
        with np.load(CACHE/f'{src}.npz') as f:
            formulas.update(f['formula'].tolist())
            exclude.update(map(sha,f['key']))
    with gzip.open(CACHE/'test.tsv.gz','rt') as h:
        rows=[s.rstrip('\r\n').split('\t') for s in h]
    counts=Counter(input_spectra=len(rows))
    selected={}
    for r in sorted(rows,key=lambda r:sha(r[0])):
        idx,mz,it,s,k,form,_,_,mass,_,inst=r[:11]
        p=float(mass)
        if inst not in ['QTOF','Orbitrap'] or not 100<=p<=900:continue
        counts['instrument_mass']+=1
        if form in formulas or sha(k[:14]) in exclude:continue
        counts['unused']+=1
        if not form or form in selected or s not in pools or len(pools[s])<2 or s not in pools[s]:continue
        x=np.fromstring(mz,sep=',',dtype='f')
        y=np.fromstring(it,sep=',',dtype='f')
        if len(x)<5 or not np.any((x>0)&(x<p-1.5)&(y>0)):continue
        assert len(x)==len(y) and np.all(np.isfinite(x+y))
        selected[form]=(idx,s,p,inst,x,y,k)
    # Pre-score consistency check after a duplicated key mapped to different formulas.
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula,CalcExactMolWt
    counts['before_qc']=len(selected)
    for f,(_,s,m,_,_,_,key) in list(selected.items()):
        mol=Chem.MolFromSmiles(s)
        if mol is None or CalcMolFormula(mol)!=f or Chem.MolToInchiKey(mol)[:14]!=key[:14]:
            counts['identity_mismatch']+=1
            del selected[f]
        elif abs(CalcExactMolWt(mol)+1.00727647-m)>.02:
            counts['precursor_mismatch']+=1
            del selected[f]
    ids,smiles,mass,inst,mz,it,keys=zip(*selected.values())
    counts['reservoir']=len(ids)
    assert len(set(keys))==len(ids) and len(set(selected))==len(ids)
    d=dict(key=ids,qprec=np.array(mass),qit=np.concatenate(it),qmz=np.concatenate(mz),
           qlen=np.array(list(map(len,mz))))
    neighbors={}
    kinds=np.array(inst)
    for i,p in enumerate(mass):
        dif=abs(d['qprec']/p-1)
        dif[i]=np.inf
        dif[kinds!=inst[i]]=np.inf
        ix=np.argsort(dif,kind='stable')[:16]
        if dif[ix[-1]]<=.10:neighbors[i]=ix
    counts.update(kinds[list(neighbors)])
    counts['queries']=len(neighbors)
    sizes=np.array([len(pools[smiles[i]]) for i in neighbors])
    counts.update({'min_pool':int(min(sizes)),'max_pool':int(max(sizes)),
                   'median_pool':float(np.median(sizes)),'mean_pool':float(np.mean(sizes))})
    counts['sample_digest']=sha('\n'.join(ids[i] for i in neighbors))
    print(counts,flush=True)
    (OUT/'external_selection.json').write_text(json.dumps(counts,indent=2)+'\n')
    return binned(d,'q'),smiles,neighbors,kinds

def inference(x,prefix=""):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(3)
    q=torch.from_numpy(x)
    z=np.zeros((len(x),1024),dtype='d')
    bias=np.zeros(1024,dtype='d')
    for src in 'AB':
        with np.load(CACHE/f'{src}.npz') as d:t=torch.from_numpy(binned(d,'t'))
        for seed in SEEDS:
            for j,mask in enumerate(split(len(t)//2,seed)[:2]):
                model=neural()
                model.load_state_dict(load_file(str(CACHE/f'{prefix}{src}_{seed}_{j}.safetensors')))
                model.eval()
                z+=predict(model,q)
                bias+=predict(model,t[mask]).mean(0,dtype='d')
        del t
    return z/12,bias/12

def expected(better,tied):
    ranks=better+np.arange(1,tied+1)
    return [(ranks==1).mean(),(ranks<=10).mean(),(1/ranks).mean()]

def main():
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    with gzip.open(CACHE/'test_pool.json.gz','rt') as f:pools=json.load(f)
    x,smiles,neighbors,kinds=select(pools)
    prefix='pair_' if '--pairwise' in sys.argv else ''
    z,bias=inference(x,prefix)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    labels=['raw','local','pooled','train','random']
    perf=[]
    instruments=[]
    for j,(i,donors) in enumerate(neighbors.items()):
        if j%200==0:print(j,'of',len(neighbors),flush=True)
        candidates=pools[smiles[i]]
        assert candidates.count(smiles[i])==1
        target=candidates.index(smiles[i])
        mols=[Chem.MolFromSmiles(s) for s in candidates]
        if any(m is None for m in mols):raise ValueError(f'Failed to parse list {j}')
        fp=np.asarray([gen.GetFingerprintAsNumPy(m) for m in mols],dtype='f')
        same=(kinds==kinds[i])
        same[i]=False
        zs=np.stack([z[i],z[i]-z[donors].mean(0),z[i]-z[same].mean(0),z[i]-bias])
        scores=np.einsum('ij,kj->ik',fp,zs)
        assert np.isfinite(scores).all()
        res=[expected(int((a>a[target]).sum()),int((a==a[target]).sum())) for a in scores.T]
        res.append(expected(0,len(fp)))
        perf.append(res)
        instruments.append(kinds[i])
    a=np.array(perf)
    inst=np.array(instruments)
    table=[]
    for group in ['All']+sorted(set(inst)):
        mat=a if group=='All' else a[inst==group]
        d={f'{name}_{stat}':mat[:,i,j] for i,name in enumerate(labels)
           for j,stat in enumerate(['top1','top10','mrr'])}
        for k in ['top1','top10','mrr']:
            for ref in ['raw','pooled','train']:
                d[f'local_minus_{ref}_{k}']=d['local_'+k]-d[ref+'_'+k]
        report(table,group,'MassSpecGym',d)
    write(prefix+'external',table)

if __name__=='__main__':main()
