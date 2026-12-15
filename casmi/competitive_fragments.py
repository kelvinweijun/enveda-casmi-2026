"""Weight query fragments by how many competing structures contain a matching ion."""
import numpy as np
from numba import njit

from .reference_consensus import raw_peaks,signature

ARMS=('cosine','specific','permuted')


def prepare(mz,intensity,precursor):
    m,v=raw_peaks(mz,intensity)
    sig=signature(m,v)
    if not len(m):
        return None
    ok=(m>=25.)&(m<precursor-1.6)&(v>=.008*v.max())
    m,v=m[ok],v[ok]
    if len(m)<4:
        return None
    if len(m)>64:
        keep=np.sort(np.argsort(-v,kind='stable')[:64])
        m,v=m[keep],v[keep]
    w=np.sqrt(v)
    return m,w/np.linalg.norm(w),sig


@njit(cache=True)
def aligned(q,r,amplitude):
    values=np.zeros(len(q),dtype=np.float32)
    j=0
    for i,m in enumerate(q):
        tol=min(.010,max(.0035,m*16.e-6))
        while j<len(r) and r[j]<m-tol:
            j+=1
        if j==len(r) or r[j]>m+tol:
            continue
        while j+1<len(r) and r[j+1]<=m+tol and abs(r[j+1]-m)<abs(r[j]-m):
            j+=1
        values[i]=amplitude[j]
        j+=1
    return values


def scan_matches(query,references,copies):
    mz,weight,sig=query
    rows=[]
    for ref in references:
        key,rm,rw,signature_=ref
        if signature_ in copies:
            continue
        vector=aligned(mz,rm,rw)
        dot=float(vector@weight)
        if dot>=.9999 and np.count_nonzero(vector)>=min(len(mz),len(rm))-.5:
            continue
        rows.append((key,vector))
    if not rows:
        return None
    ids,inverse=np.unique([r[0] for r in rows],return_inverse=True)
    matrix=np.stack([r[1] for r in rows])
    return ids,inverse,matrix,weight,np.random.default_rng(int.from_bytes(sig[:4],'big')).permutation(len(mz))


def score_scan(matches,exclude=()):
    if matches is None:
        return {}
    ids,inverse,matrix,q,permutation=matches
    if exclude:
        allowed=np.array([k not in exclude for k in ids])
        keep=allowed[inverse]
        if not keep.any():
            return {}
        inverse=np.cumsum(allowed)[inverse[keep]]-1
        ids,matrix=ids[allowed],matrix[keep]
    present=np.zeros((len(ids),len(q)),dtype=bool)
    np.logical_or.at(present,inverse,matrix>0.)
    # One structural vote per fragment, irrespective of the number of library scans.
    freq=present.sum(axis=0)
    weights=1.+np.minimum(2.5,np.log((len(ids)+1.)/(freq+1.)))
    weights[freq==0]=1.
    real=q*weights
    perm=q*weights[permutation]
    vectors=np.column_stack((q,real/np.linalg.norm(real),perm/np.linalg.norm(perm)))
    scores=matrix@vectors
    scores[:,1:]=.35*scores[:,0,None]+.65*scores[:,1:]
    peaks=(matrix>0).sum(axis=1)
    scores[peaks<4]=0.
    top=np.zeros((len(ids),len(ARMS)))
    np.maximum.at(top,inverse,scores)
    # Count matched peaks for the scan actually supplying each best score.
    counts=np.zeros_like(top,dtype=int)
    for j in range(len(ARMS)):
        np.maximum.at(counts[:,j],inverse,np.where(scores[:,j]==top[inverse,j],peaks,0))
    return {k:(v,n) for k,v,n in zip(ids,top,counts) if v.max()>=.35}


def aggregate(scans):
    result={}
    for mid in {key for scan in scans for key in scan}:
        observations=[scan[mid] for scan in scans if mid in scan]
        scores=np.stack([o[0] for o in observations])
        counts=np.stack([o[1] for o in observations])
        result[mid]={}
        for j,arm in enumerate(ARMS):
            order=np.argsort(-scores[:,j],kind='stable')
            first=order[0]
            s=scores[first,j]
            second=scores[order[1],j] if len(order)>1 else 0.
            # Each additional observation must support the same identity.
            vote=s+.12*max(0.,second-.55)
            result[mid][arm]=(float(vote),float(s),float(second),int(counts[first,j]))
    return result


def decide(result,arm):
    order=sorted(result,key=lambda k:(-result[k][arm][0],k))
    if not order:
        return [],None
    key=order[0]
    score,peak,repeat,fragments=result[key][arm]
    rival=result[order[1]][arm][0] if len(order)>1 else 0.
    confident=(peak>=.78 and fragments>=5 and score-rival>=.055 and
               (repeat>=.65 or (peak>=.94 and fragments>=9)))
    return order[:25],key if confident else None
