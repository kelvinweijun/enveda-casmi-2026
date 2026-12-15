"""Use family-level contrasts once per family to reduce duplicate neural votes."""
import numpy as np


def family_features(mat,signal):
    x=np.asarray(mat,float)
    sig=np.asarray(signal,float)
    if (x.ndim!=2 or x.shape[1]!=12 or x.shape[0]<3 or sig.shape!=(len(x),)
            or not np.isfinite(x).all() or not np.isfinite(sig).all()):
        return None
    # Fingerprint, graph, fragmentation and the existing four-scorer block.
    raw=np.stack([x[:,:4].mean(1),x[:,4:6].mean(1),x[:,6:8].mean(1),
                  x[:,8:]@np.array([.48,.22,.16,.14])],axis=1)
    z=(raw-raw.mean(0))/np.maximum(.1,raw.std(0))
    rank=np.argsort(np.argsort(-z,axis=0,kind='stable'),axis=0,kind='stable')
    # A rank-based vote and the second-worst standardized family score.
    consensus=np.sort(z,axis=1)[:,1]
    vote=(1./(1.+rank)).mean(1)
    return np.column_stack((sig,z[:,0],z[:,1],z[:,2],z[:,3],consensus,vote))


def propose(mat,signal,weights,mode):
    n=len(mat)
    prior=-np.log1p(np.arange(n))
    baseline=prior+.31*np.asarray(signal)
    base=[0,*list(1+np.argsort(-baseline[1:],kind='stable'))]
    f=family_features(mat,signal)
    if f is None or mode=='control':
        return base
    alt=prior+f@np.asarray(weights)
    if mode=='tail':
        # Average the learned and published utilities, keeping the winner.
        score=.5*baseline+.5*alt
        return [0,*list(1+np.argsort(-score[1:],kind='stable'))]
    if mode=='family':
        # Require the challenger to win across representations, including the new ones.
        cand=[j for j in base[1:5] if (f[j,1:5]>f[0,1:5]).all() and
              f[j,0]-f[0,0]>.8 and alt[j]>alt[0]]
        if cand:
            j=max(cand,key=lambda i:alt[i])
            base.remove(j)
            base.insert(0,j)
        return base
    if mode=='residual':
        # Compare the three newer families against an already neural-ranked incumbent.
        residual=prior+.45*f[:,1:4].mean(1)
        score=.5*baseline+.5*residual
        return [0,*list(1+np.argsort(-score[1:],kind='stable'))]
    raise ValueError(mode)
