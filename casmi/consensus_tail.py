"""Restrict upward moves to comparisons supported by both neural blocks."""
import numpy as np


def dual_order(signal,old,new):
    signal=np.asarray(signal,dtype=float)
    old=np.asarray(old,dtype=float)
    new=np.asarray(new,dtype=float)
    rank=np.log1p(np.arange(len(signal)))
    base=[0,*list(1+np.argsort((rank-.31*signal)[1:],kind='stable'))] if len(signal) else []
    if (len(base)<3 or old.shape!=signal.shape or new.shape!=signal.shape or
            not np.isfinite(old).all() or not np.isfinite(new).all() or not np.isfinite(signal).all()):
        return base
    utility=.87*signal-rank
    # Stable insertion with a strict veto at each pair boundary, including ties.
    order=base.copy()
    for j in range(2,len(order)):
        while j>1:
            a,b=order[j-1],order[j]
            if not (utility[b]>utility[a] and old[b]>old[a] and new[b]>new[a]):
                break
            order[j-1],order[j]=b,a
            j-=1
    return order
