"""Discount repeated structural splits in a fixed shortlist of fingerprint candidates."""
import numpy as np


def split_scores(matrix,logits):
    """A fingerprint bit and its complement induce the same partition of the candidates."""
    x=np.asarray(matrix,dtype=np.uint8)
    z=np.asarray(logits,dtype=float)
    if x.ndim!=2 or x.shape[1]!=len(z) or not len(x):
        raise ValueError('Incompatible candidate and fingerprint shapes')
    # Orient all partitions relative to the first candidate. Rankings are unchanged
    # by flipping a column if the corresponding coefficient also changes sign.
    diff=x^x[:1]
    varying=diff.any(axis=0)
    columns=np.ascontiguousarray(np.packbits(diff[:,varying].T,axis=1))
    if not varying.any():
        return np.zeros((len(x),4)),0
    tags=columns.view(np.dtype((np.void,columns.shape[1]))).ravel()
    _,ids,counts=np.unique(tags,return_inverse=True,return_counts=True)
    scale=counts[ids].astype(float)
    w=z[varying]
    # Permuting multiplicities preserves their distribution and destroys the
    # association with repeated fragment patterns.
    random_scale=np.random.default_rng(261212).permutation(scale)
    weights=np.column_stack([w,w/np.sqrt(scale),w/scale,w/np.sqrt(random_scale)])
    return x[:,varying]@weights,len(counts)


def choose_order(scores):
    """Use two corrected margins to corroborate adjacent changes to a strong parent."""
    n=len(scores)
    parent=list(range(n))
    normalized=(scores-scores.mean(0))/np.maximum(scores.std(0),1.e-7)
    results={}
    for j,arm in enumerate(('raw','sqrt','linear','permuted')):
        results[arm]=np.argsort(-scores[:,j],kind='stable').tolist()
        rerank=-np.log(np.arange(1.,n+1.))+.6*normalized[:,j]
        results[arm+'_tail']=[0,*list(1+np.argsort(-rerank[1:],kind='stable'))]
    for arm,j in [('corroborated',1),('control',3)]:
        best=results['raw'][0]
        margin=normalized[best]-normalized[0]
        use=(best in (1,2) and best==results['sqrt' if j==1 else 'permuted'][0] and
             min(margin[0],margin[j])>=.65)
        results[arm]=[best,*[i for i in parent if i!=best]] if use else parent
    return results
