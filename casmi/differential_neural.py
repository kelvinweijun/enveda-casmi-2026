"""Rank challengers using absolute margins from two related forward and two discriminative models."""
import numpy as np


def neural_proposals(smiles,values,formulas):
    """Use the first twelve entries. Treat V9 and V10 as one family, counting the weaker margin."""
    n=min(12,len(smiles))
    x=np.asarray(values,dtype=float)[:n]
    empty={k:0 for k in ('unanimous','absolute','isomer','formula','strong','runner','top_vote','shuffled')}
    if n<2 or x.shape!=(n,4) or not np.isfinite(x[0]).all() or not formulas[0]:
        return empty
    valid=np.isfinite(x).all(axis=1)
    if valid.sum()<2:
        return empty
    same=np.array([bool(f) and f==formulas[0] for f in formulas[:n]])
    real=np.array([bool(f) for f in formulas[:n]]) & valid
    x=np.where(valid[:,None],x,x[0])
    scale=np.maximum(x[valid].std(0),[.04,.04,1.,.5])
    def select(mask,score):
        eligible=mask & real & (np.arange(n)>0)
        return int(np.argmax(np.where(eligible,score,-np.inf))) if eligible.any() else 0
    def score(z):
        delta=z-z[0]
        # Require all four directions. A tiny absolute difference between simulated
        # spectra should not become decisive just because the whole list is similar.
        margins=delta/np.array([.05,.05,1.,.5])
        worst=margins.min(1)
        severity=np.minimum(margins,4.)
        evidence=.5*worst+.5*(np.minimum(severity[:,0],severity[:,1])+severity[:,2]+severity[:,3])/3.
        return worst,evidence
    worst,evidence=score(x)
    rel=((x-x[0])/scale).min(1)
    # Deterministic negative control fixes the leader and reverses all challenger scores.
    negative=x.copy()
    negative[1:]=x[1:][::-1]
    bad,negative_score=score(negative)
    winner=((x>=x[valid].max(axis=0)-1.e-8).sum(1)>=2)
    return dict(unanimous=select((rel>0)&same,rel),
                absolute=select(worst>=1.,evidence),
                isomer=select((worst>=1.)&same,evidence),
                formula=select((worst>=1.)&~same,evidence),
                strong=select(worst>=2.,evidence),
                runner=select((worst>=1.)&(np.arange(n)<=3),evidence),
                top_vote=select((worst>=1.)&winner,evidence),
                shuffled=select(bad>=1.,negative_score))


def move_guess(order,position,slot=1):
    if position<slot or position>=len(order):
        return order
    return order[:slot-1]+[order[position]]+order[slot-1:position]+order[position+1:]
