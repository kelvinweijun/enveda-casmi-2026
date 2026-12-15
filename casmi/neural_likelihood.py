"""A regularized conditional choice model for already scored shortlists."""
import numpy as np


def shortlist_features(values,formulas):
    x=np.asarray(values,float)
    valid=np.isfinite(x).all(1)
    if len(x)<2 or not valid[0] or valid.sum()<2:
        return None
    # Center each query by its own background. Keep the raw distances for a
    # second signal when several nearly indistinguishable candidates remain.
    x=np.where(valid[:,None],x,x[0])
    center=x[valid].mean(0)
    spread=x[valid].std(0)
    unit=np.array([.10,.10,2.,1.])
    raw=np.clip((x-center)/unit,-4,4)
    scale=np.maximum(spread,unit*.5)
    z=np.clip((x-center)/scale,-3,3)
    # Avoid giving two separately trained versions of the same forward-model
    # family twice the weight of either discriminative model.
    def group(a):
        return np.column_stack([a[:,:2].mean(1),a[:,2:]])
    raw=group(raw)
    z=group(z)
    ranks=np.arange(1,len(z)+1,dtype=float)
    # Competitive evidence for each candidate against the strongest rival
    # within the formula and the strongest rival from another formula.
    within=[]
    across=[]
    forms=np.asarray(formulas)
    for i in range(len(z)):
        def compare(mask):
            mask=mask & valid & (ranks!=i+1)
            if not mask.any():
                return 0.
            return np.clip(z[i].mean()-z[mask].mean(1).max(),-2.,2.)
        within.append(compare(forms==forms[i]))
        across.append(compare(forms!=forms[i]))
    f=np.column_stack([-np.log(ranks),ranks==1,raw,z,z.min(1),within,across])
    return f-f[0],valid


def choice_order(features,weights,threshold=0.,tail=False):
    f,valid=features
    scores=f@np.asarray(weights)
    scores[~valid]=-np.inf
    order=list(range(len(valid)))
    leader=int(np.argmax(scores))
    if leader!=0 and scores[leader]>threshold:
        order.insert(0,order.pop(leader))
    if tail:
        selected=[i for i in order[1:] if valid[i]]
        revised=iter(sorted(selected,key=lambda j:-scores[j]))
        order=[order[0]]+[next(revised) if valid[i] else i for i in order[1:]]
    return order
