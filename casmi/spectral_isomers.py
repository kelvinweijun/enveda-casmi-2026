"""Estimate isomer support from the other leaders and their fragment and loss spectra."""
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
from scipy import sparse

from .analogue_neighborhood import encode_spectra


def spectral_kernel(q,ids):
    def unit(mat):
        norm=np.sqrt(mat.multiply(mat).sum(axis=1).A1)
        return mat.multiply((1./np.maximum(norm,1.e-8))[:,None]).tocsr()
    lookup={k:i for i,k in enumerate(ids)}
    n=len(ids)
    K=np.zeros((n,n),dtype=np.float32)
    data=q.loc[q.molecule_id.isin(lookup)]
    for _,g in data.groupby('adduct',sort=False,observed=True):
        if g.molecule_id.nunique()<2:
            continue
        ix=g.molecule_id.map(lookup).to_numpy()
        x=unit(encode_spectra(g[['ms2_mzs','ms2_normalized_intensities','precursor_mz']].itertuples(index=False,name=None)))
        merge=sparse.csr_matrix((np.ones(len(ix),np.float32),(ix,np.arange(len(ix)))),shape=(n,len(ix)))
        a=unit(merge@x)
        # Downweight common background peaks and ubiquitous neutral losses.
        df=(a>0).sum(axis=0).A1
        a=unit(a.multiply(np.sqrt(np.log1p(len(set(ix))/(df+1.)))).tocsr())
        K=np.maximum(K,(a@a.T).toarray())
    np.fill_diagonal(K,0.)
    return K


def structure_kernel(lists):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    parsed={}
    for seq in lists:
        for s in seq[:8]:
            if s in parsed:
                continue
            m=Chem.MolFromSmiles(s)
            parsed[s]=(rdMolDescriptors.CalcMolFormula(m),gen.GetCountFingerprint(m)) if m else ('',None)
    leaders=[i for i,seq in enumerate(lists) if seq and parsed[seq[0]][1] is not None]
    ref=[parsed[lists[i][0]][1] for i in leaders]
    result=[]
    for i,seq in enumerate(lists):
        seq=seq[:8]
        kernel=np.zeros((len(seq),len(lists)),dtype=np.float32)
        for j,s in enumerate(seq):
            if parsed[s][1] is not None:
                kernel[j,leaders]=DataStructs.BulkTanimotoSimilarity(parsed[s][1],ref)
        kernel[:,i]=0
        result.append(([parsed[s][0] for s in seq],kernel))
    return result


def support(kernel,features):
    out=[]
    for i,(formula,sim) in enumerate(features):
        row=kernel[i].copy()
        row[i]=0
        if not len(formula):
            out.append(np.zeros(0))
            continue
        # Suppress exact repetitions of candidates across lists.
        row[sim.max(0)>.999]=0
        best=np.argsort(-row,kind='stable')[:8]
        w=np.maximum(row[best]-.075,0.)**2
        # Shrink toward zero for sparse support and subtract unconditional similarity.
        bg=sim.mean(1)
        evidence=((sim[:,best]-bg[:,None])@w)/(.025+w.sum())
        out.append(evidence)
    return out


def rerank_isomers(formula,evidence,mode):
    order=list(range(len(formula)))
    start=0 if mode=='lead' else 1
    for f in sorted(set(formula[start:])):
        slots=[j for j in range(start,len(formula)) if f and formula[j]==f]
        if len(slots)<2:
            continue
        if mode=='lead':
            if slots[0]!=0:
                continue
            j=max(slots[:3],key=lambda k:evidence[k])
            if j<=2 and evidence[j]-evidence[0]>.14:
                order[0],order[j]=j,0
        elif mode=='weak':
            sorted_slots=sorted(slots,key=lambda k:np.log1p(k)-4.*evidence[k])
            for j,k in zip(slots,sorted_slots):
                order[j]=k
        elif mode=='guarded':
            top=slots[0]
            j=max(slots,key=lambda k:evidence[k])
            if evidence[j]>0.10 and evidence[j]-evidence[top]>.08:
                order[top],order[j]=j,top
        else:
            raise ValueError(mode)
    return order
