"""Insert newly generated structures using measured reference and acquisition support."""
from .scoring_identity import scored_rank


def insert_proposals(anchor, guesses, supports, library_score, policy):
    order = list(anchor)
    if len(order) < 4 or not guesses or library_score >= .825:
        return order
    if policy not in ('fourth', 'evidence', 'coverage'):
        raise ValueError('Unrecognized analogue insertion policy')
    for j, candidate in enumerate(guesses[:3] if policy == 'coverage' else guesses[:1]):
        if scored_rank(order, candidate):
            continue
        info = supports[j]
        corroborated = info['references'] >= 2 or info['acquisitions'] >= 2
        if policy == 'fourth':
            slot = 4
        elif policy == 'evidence':
            if info['cosine'] < .65 or not corroborated:
                continue
            slot = 3
        else:
            if j and (not corroborated or info['cosine'] < .65):
                continue
            slot = 4 if j == 0 else (10 if j == 1 else 17)
        order.insert(min(slot - 1, len(order)), candidate)
        order = order[:25]
    return order
