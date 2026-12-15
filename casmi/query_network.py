"""Use precursor shifts and measured fragmentation to connect different challenge molecules."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .analogue_neighborhood import encode_spectra
from .chemistry import ADDUCTS,formula_mass,neutral_mass
from .reference_consensus import raw_peaks,signature

TRANSFORMS=('H2','CH2','O','H2O','CO','CH2O','CO2','C2H2O','C3H2O3','C5H8',
            'C5H8O4','C6H10O4','C6H10O5','C6H8O6','SO3','HPO3','C9H6O2','C9H6O3')
SHIFT=np.asarray([formula_mass(f) for f in TRANSFORMS])
FINGERPRINT=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)


def measurements(q,prepare):
    q=q.loc[q.adduct.isin(ADDUCTS)].copy()
    q['mass']=neutral_mass(q.precursor_mz.to_numpy(),q.adduct.to_numpy())
    masses=q.groupby('molecule_id').mass.median().to_dict()
    spectra=defaultdict(lambda:defaultdict(list))
    for (m,adduct),rows in q.groupby(['molecule_id','adduct'],sort=False):
        candidates=[]
        for r in rows.itertuples(index=False):
            mz,v=raw_peaks(r.ms2_mzs,r.ms2_normalized_intensities)
            mask=(mz<r.precursor_mz-1.5)&(mz>30.)
            if not mask.any():
                continue
            clean=mask&(v>=.01*v[mask].max())
            if clean.sum()<5:
                continue
            pm,pi=prepare(mz[clean],v[clean],r.precursor_mz)
            energy=r.collision_energy_ev
            tag=() if energy is None else tuple(np.round(np.asarray(energy,float).ravel(),1))
            candidates.append((min(len(pm),64),tag,signature(mz,v),r.precursor_mz,pm,pi))
        # One acquisition per collision setting contributes to replication.
        distinct={}
        for n,tag,sig,prec,pm,pi in sorted(candidates,key=lambda x:-x[0]):
            if tag not in distinct:
                distinct[tag]=(sig,prec,pm,pi)
        spectra[m][adduct]=list(distinct.values())[:5]
    return masses,spectra


def spectral_neighbors(q,masses):
    """Find mutual neighbors in fragment/loss space without assuming a neutral mass change."""
    from scipy import sparse
    edges=set()
    for _,frame in q.loc[q.adduct.isin(ADDUCTS)].groupby('adduct',sort=False):
        indices,ids=pd.factorize(frame.molecule_id,sort=True)
        if len(ids)<2:
            continue
        raw=encode_spectra(frame[['ms2_mzs','ms2_normalized_intensities','precursor_mz']].itertuples(index=False,name=None))
        norm=np.sqrt(np.asarray(raw.multiply(raw).sum(axis=1)).ravel())
        raw=raw.multiply((1./np.maximum(norm,1.e-8))[:,None]).tocsr()
        agg=sparse.csr_matrix((np.ones(len(indices),np.float32),(indices,np.arange(len(indices)))),
                              shape=(len(ids),len(indices)))@raw
        norm=np.sqrt(np.asarray(agg.multiply(agg).sum(axis=1)).ravel())
        pooled=agg.multiply((1./np.maximum(norm,1.e-8))[:,None]).tocsr()
        similar=(pooled@pooled.T).toarray()
        m=np.asarray([masses[k] for k in ids])
        gaps=np.abs(m[:,None]-m)
        similar[(gaps<1.)|(gaps>300.)]=-np.inf
        top=[set(j for j in np.argsort(-row,kind='stable')[:10] if row[j]>=.12) for row in similar]
        edges.update((ids[i],ids[j]) for i,neighbors in enumerate(top) for j in neighbors if i<j and i in top[j])
    return edges


def links(q,prepare,modified_cosine,free_shift=False):
    masses,spectra=measurements(q,prepare)
    peers=spectral_neighbors(q,masses) if free_shift else set()
    output=[]
    for a,b in combinations(sorted(masses),2):
        delta=abs(masses[a]-masses[b])
        error=np.abs(SHIFT-delta)
        k=int(np.argmin(error))
        tolerance=max(.004,12.e-6*max(masses[a],masses[b]))
        known=error[k]<=tolerance
        if not known and (a,b) not in peers:
            continue
        matches=[]
        for adduct in spectra[a].keys()&spectra[b].keys():
            for sig,p,mz,v in spectra[a][adduct]:
                for sig2,p2,mz2,v2 in spectra[b][adduct]:
                    if sig==sig2:
                        continue
                    sim,shared=modified_cosine(mz,v,mz2,v2,p-p2,.018)
                    if shared>=5 and sim>=.55:
                        matches.append((sim,shared,sig,sig2))
        if not matches:
            continue
        ranked=sorted(matches,key=lambda x:(-x[0],-x[1]))
        first=ranked[0]
        second=next((r[0] for r in ranked[1:] if r[2]!=first[2] and r[3]!=first[3]),0.)
        if (first[0]>=.83 and first[1]>=7) or (first[0]>=.72 and second>=.65):
            output.append((a,b,TRANSFORMS[k] if known else 'other',first[0],second,first[1]))
    return pd.DataFrame(output, columns=['a','b','formula_shift','similarity','replicate','fragments']),masses


@lru_cache(maxsize=50000)
def fingerprint(smiles):
    m=Chem.MolFromSmiles(smiles)
    return FINGERPRINT.GetFingerprint(m) if m is not None else None


def neighborhood(mid,edges,masses,control):
    linked=[]
    for e in edges.itertuples(index=False):
        if mid not in (e.a,e.b):
            continue
        other=e.b if e.a==mid else e.a
        linked.append((other,e.similarity,e.replicate))
    if not control:
        return linked
    blocked={mid}|{t[0] for t in linked}
    available=set(masses)-blocked
    result=[]
    for m,sim,rep in sorted(linked,key=lambda r:-r[1]):
        if not available:
            break
        donor=min(available,key=lambda k:(abs(masses[m]-masses[k]),k))
        available.remove(donor)
        result.append((donor,sim,rep))
    return result


def rerank(mid,orders,strengths,neighbors):
    parent=orders[mid]
    if len(parent)<2 or strengths.get(mid,0.)>=.90 or not neighbors:
        return parent,parent
    n=min(12,len(parent))
    y=[fingerprint(s) for s in parent[:n]]
    pooled=[]
    for other,sim,rep in neighbors:
        source=orders.get(other,[])[:3]
        if not source:
            continue
        top=[fingerprint(s) for s in source]
        if any(s is None for s in top):
            continue
        values=np.zeros(n)
        for j,f in enumerate(y):
            if f is not None:
                hits=np.asarray(DataStructs.BulkTanimotoSimilarity(f,top))
                values[j]=.65*hits[0]+.35*hits.max()
        weight=max(.01,sim-.55)*(1.+rep)*(2. if strengths.get(other,0.)>=.90 else 1.)
        pooled.append((weight,values))
    if not pooled:
        return parent,parent
    v=np.average([v for _,v in pooled],axis=0,weights=[w for w,_ in pooled])
    posterior=-np.log(np.arange(1.,n+1.))+4.*v
    tail=[parent[0],*[parent[i] for i in 1+np.argsort(-posterior[1:],kind='stable')],*parent[n:]]
    top=int(np.argmax(posterior[:min(3,n)]))
    # A first-choice revision needs a measured library anchor or independent replicated neighbors.
    supported=any(strengths.get(m,0.)>=.90 and r>=.65 for m,_,r in neighbors) or sum(r>=.65 for _,_,r in neighbors)>=2
    if supported and top and v[top]-v[0]>=.25:
        return tail,[parent[top],*[s for s in tail if s!=parent[top]]]
    return tail,tail
