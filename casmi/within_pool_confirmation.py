"""Use agreement across prior weights to identify a specific runner-up in the main list."""
import numpy as np

from .pubchem_consensus import PRIOR_WEIGHTS


def stable_member(z,pop,identity_at,pool,limit=32):
    winners, pool_gaps, global_gaps = [], [], []
    for weight in PRIOR_WEIGHTS:
        scores = z + weight * pop
        order = np.argsort(-scores,kind='stable')[:limit]
        if not len(order):
            return None
        # The score at the truncation point bounds every unseen competitor.
        bound = float(scores[order[-1]]) if len(order) < len(scores) else -np.inf
        seen, entries = set(), []
        for index in order:
            key = identity_at(int(index))
            if key is not None and key not in seen:
                entries.append((key,float(scores[index])))
                seen.add(key)
        members = [(k,s) for k,s in entries if k in pool]
        if not members:
            return None
        winner, score = members[0]
        other = members[1][1] if len(members)>1 else bound
        rival = max((v for k,v in entries if k!=winner),default=bound)
        winners.append(winner)
        pool_gaps.append(score-max(bound,other))
        global_gaps.append(score-max(bound,rival))
    if len(set(winners)) != 1:
        return None
    return winners[0],min(pool_gaps),min(global_gaps)


def reorder(order, decision, first_from_main):
    second, first = list(order),list(order)
    if decision is None:
        return second,first
    key, pool_margin, all_margin = decision
    if key not in order[1:12] or pool_margin <= .75:
        return second,first
    second.remove(key)
    second.insert(1,key)
    first = list(second)
    if first_from_main and key in order[1:6] and all_margin > .75:
        first.remove(key)
        first.insert(0,key)
    return second,first
