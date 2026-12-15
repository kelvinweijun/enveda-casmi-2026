"""Estimate candidate probabilities from overlapping, unequally reliable searches."""
import numpy as np
from scipy.optimize import minimize

from casmi.catalogue_mixture import CHANNELS, agreed_tail


def choice_set(channels, library_max=None):
    """Build candidate features using only retrieval ranks and measured reference confidence."""
    ranks = {}
    for name in CHANNELS:
        lookup = {}
        for rank,key in enumerate(channels.get(name,[])[:25],1):
            if key:
                lookup.setdefault(key,rank)
        ranks[name] = lookup
    keys = list(dict.fromkeys(key for name in CHANNELS for key in ranks[name]))
    matrix = np.array([[ranks[name].get(k,0) for name in CHANNELS] for k in keys],dtype=float).reshape(-1,3)
    p,s,d = np.divide(1.,np.sqrt(matrix),out=np.zeros_like(matrix),where=matrix>0).T
    p1,s1,d1 = (matrix==1).T
    top = {k:set(list(ranks[k])[:5]) for k in CHANNELS}
    db_agreement = len(top['library'] & top['documentation']) / 5.
    parent_agreement = len(top['library'] & top['parent']) / 5.
    confidence = 0. if library_max is None else float(np.clip((library_max-.2)/.75,0.,1.))
    features = np.column_stack((p,p1,s,s1,d,d1,p*s,p*d,s*d,np.maximum(s-d,0.),s*(1.-db_agreement),
                                p*parent_agreement,confidence*p,confidence*p1,np.zeros(len(keys))))
    offsets = -1.15*np.log(np.where(matrix[:,0]>0,matrix[:,0],40.))
    # A distinct, unreturned choice trains the normalizer when all engines miss.
    features = np.vstack((features,np.zeros(features.shape[1])))
    features[-1,-1] = 1.
    return keys,features,np.append(offsets,-1.5)


def fit(examples,ridge=.015):
    """Fit a conditional logit, with equal aggregate weight for each training domain."""
    matrices,offsets,positives,weights = [],[],[],[]
    domains = {}
    for row in examples:
        domains[row['domain']] = domains.get(row['domain'],0.)+row.get('weight',1.)
    for row in examples:
        keys,matrix,base = choice_set(row['channels'],row.get('library_max'))
        truth = set(row['truth'])
        present = [key in truth for key in keys]
        matrices.append(matrix)
        offsets.append(base)
        positives.extend([*present,not any(present)])
        weights.append(row.get('weight',1.)/domains[row['domain']]/len(domains))
    sizes = np.array([len(x) for x in offsets])
    starts = np.r_[0,np.cumsum(sizes[:-1])]
    X = np.concatenate(matrices)
    base = np.concatenate(offsets)
    right = np.array(positives)
    weights = np.asarray(weights)
    group = np.repeat(np.arange(len(weights)),sizes)

    def objective(coef):
        logit = base+X@coef
        exp = np.exp(logit-np.maximum.reduceat(logit,starts)[group])
        den = np.add.reduceat(exp,starts)
        num = np.add.reduceat(exp*right,starts)
        loss = weights@(np.log(den)-np.log(num)) + .5*ridge*(coef@coef)
        residual = exp*(1./den[group]-right/num[group])*weights[group]
        return loss,X.T@residual+ridge*coef

    result = minimize(objective,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,
                      options=dict(maxiter=180,ftol=1.e-12,gtol=1.e-7))
    if not result.success or not np.isfinite(result.fun):
        raise ValueError('Conditional choice fit failed: '+str(result.message))
    return result.x.tolist()


def predict(channels,models,library_max=None):
    parent = list(channels['parent'])
    keys,X,offset = choice_set(channels,library_max)
    if not keys or (library_max is not None and library_max>=.9):
        return dict(full=parent,guarded_head=parent,guarded_tail=parent)
    scores = offset[:-1,None]+X[:-1]@np.asarray(models).T
    order = np.argsort(-scores[:,0],kind='stable')
    ranked = [keys[i] for i in order]
    if not parent or parent[0] not in keys:
        return dict(full=ranked[:25],guarded_head=parent,guarded_tail=parent)
    guarded = parent
    contender = ranked[0]
    library,docs = channels['library'],channels['documentation']
    backed = contender in library[:3] and (contender in parent[:5] or (library[:1]==docs[:1]==[contender]))
    if contender!=parent[0] and backed:
        margins = scores[order[0]]-scores[keys.index(parent[0])]
        if np.min(margins)>=np.log(1.75):
            guarded = [contender,*[k for k in parent if k!=contender]][:25]
    tail = guarded if guarded!=parent else agreed_tail(channels)
    return dict(full=ranked[:25],guarded_head=guarded,guarded_tail=tail)
