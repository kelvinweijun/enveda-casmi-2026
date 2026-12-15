"""Compare the PubChem challenger and the main candidate pool with the same scoring model."""
import numpy as np

PRIOR_WEIGHTS = (.10, .15, .20)


def competing_pool(z, pop, key_at, pool, limit=32):
    """Find the highest-scoring pool member or an upper bound from the first 32 structures."""
    result = {}
    for weight in PRIOR_WEIGHTS:
        scores = z + weight * pop
        order = np.argsort(-scores, kind='stable')[:limit]
        if not len(order):
            continue
        for j in order:
            key = key_at(int(j))
            if key is not None and key in pool:
                result[weight] = (key, float(scores[j]))
                break
        else:
            # When no pool candidate was examined, unexamined scores cannot exceed this bound.
            result[weight] = (None, float(scores[order[-1]]))
    return result


def promotion_votes(S, pop, raw_margin, incumbent, competitors):
    baseline = (S > 6. and pop >= 5.) or raw_margin > 150.
    votes = {arm: baseline for arm in ('veto','joint','joint_without_veto','documentation')}
    if len(competitors) != len(PRIOR_WEIGHTS):
        return votes
    winner, best = competitors[.15]
    main_wins = incumbent is not None and winner == incumbent and best - S > .75
    observed = any(key is not None for key, _ in competitors.values())
    gaps = [S + (weight - .15) * pop - competitors[weight][1] for weight in PRIOR_WEIGHTS]
    eligible = S + .10 * pop > 5.5 and pop >= 8. and observed
    both = eligible and min(gaps) > .75
    votes['veto'] = baseline and not main_wins
    votes['joint'] = votes['veto'] or both
    votes['joint_without_veto'] = baseline or both
    # At the higher popularity weight, documentary support has more influence on the choice.
    votes['documentation'] = votes['veto'] or (eligible and gaps[-1] > .75)
    return votes
