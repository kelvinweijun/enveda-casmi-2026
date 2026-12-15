"""Isolated CASMI decision rules extracted from this project's notebook builders.

The upstream candidate generators and third-party neural checkpoints are external.
"""
from collections import Counter
import numpy as np
from .neural_likelihood import shortlist_features, choice_order

NEURAL_TAIL_WEIGHTS = (0.6, 0.25, 0.22969309290596213, 0.27146837096602355, 0.22468295772550495, 0.38017913388168856, 0.1500447223030702, 0.15029514993468943, 0.1967361198905257, 0.08840552957827247, 0.08768673118817018)


def reorder_tail(parent,values,forms,weights):
    if len(parent)<3 or not all(forms):
        return parent
    features=shortlist_features(values,forms)
    if features is None:
        return parent
    order=choice_order(features,weights,threshold=np.inf,tail=True)
    if order[0]!=0 or sorted(order)!=list(range(len(parent))):
        raise ValueError('Unprotected first position or invalid permutation')
    return [parent[i] for i in order]


def votes(rows,links):
    anchors=Counter(keys[0] for _,keys,_ in rows if keys)
    freq=Counter(g for key in anchors for g in links[key])
    out=[]
    for mid,keys,rank in rows:
        own=set(links[keys[0]]) if keys else set()
        scores=[]
        for key in keys:
            # Eliminate both this query and any identical anchor elsewhere.
            shared=[freq[g]-int(g in own)-int(key in anchors and keys[0]!=key) for g in links[key]]
            scores.append(max(shared,default=0))
        out.append(scores)
    return out


def guarded(keys,formulas,counts,support,method):
    order=list(range(len(keys)))
    for f in set(formulas[1:8]):
        slots=[i for i in range(1,min(8,len(keys))) if formulas[i]==f]
        if not f or len(slots)<2:
            continue
        first=slots[0]
        if counts[first]:
            continue
        for i in slots[1:]:
            if counts[i] and (method=='presence' or support[i]>=2):
                order[first],order[i]=i,first
                break
    return order


def majority_scores(top25,sig,mat):
    if mat.shape!=(len(top25),12) or not len(top25):
        return {}
    beat=mat>mat[0]
    selected=(beat[:,:8].sum(1)>4)&(beat[:,8:].sum(1)>2)
    selected[0]=True
    return {s:float(sig[i]) for i,s in enumerate(top25) if selected[i]}


def runner(order,forms,degree,signal):
    import math
    if len(order)<3 or not forms[0] or forms[1]!=forms[0]:
        return order
    b=signal.get(order[1])
    if b is None or not math.isfinite(b):
        return order
    for j in range(2,min(len(order),8)):
        x=signal.get(order[j])
        if (forms[j]==forms[0] and degree[j]>max(degree[:2]) and x is not None
                and math.isfinite(x) and x>b):
            result=order.copy()
            result[1],result[j]=result[j],result[1]
            return result
    return order


def select_index(forms,rows):
    if len(forms)<3 or not forms[1] or rows[1] is None:
        return 1
    vendors,pmid,lotus,mesh=rows[1]
    for j in range(2,min(8,len(forms))):
        if forms[j]!=forms[1] or rows[j] is None:
            continue
        v,p,l,m=rows[j]
        if v>=3*(vendors+1) and ((m>mesh and p>=pmid) or (l>lotus and p>pmid)):
            return j
    return 1
