"""Combine independently ranked candidate inventories using observed rank reliability."""
import numpy as np

CHANNELS = ('parent', 'library', 'documentation')
BUCKETS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 25))


def fit_mixture(positions):
    """Fit on labeled development queries. Zero denotes an absent correct structure."""
    positions = np.asarray(positions, dtype=int)
    if positions.ndim != 2 or positions.shape[1] != len(CHANNELS) or not len(positions):
        raise ValueError('Expected a nonempty rank matrix for all search engines')
    if np.any((positions < 0) | (positions > 25)):
        raise ValueError('Invalid observed rank')
    probabilities = np.zeros((len(CHANNELS), 26))
    for j, ranks in enumerate(positions.T):
        # One pseudocount per bucket includes the unobserved-answer bucket.
        total = len(ranks) + len(BUCKETS) + 1.
        probabilities[j, 0] = (1. + np.count_nonzero(ranks == 0)) / total
        for lo, hi in BUCKETS:
            indices = np.arange(lo, hi+1)
            count = np.count_nonzero((ranks >= lo) & (ranks <= hi))
            shape = 1. / indices
            probabilities[j, indices] = (count+1.) / total * shape / shape.sum()
    # Only the union's outside bin receives unreturned probability. The identities
    # returned by another engine receive the votes of engines that ranked them.
    likelihood = probabilities[np.arange(len(CHANNELS))[None, :], positions]
    all_missing = (positions == 0).all(axis=1)
    likelihood[(positions == 0) & ~all_missing[:, None]] = 0.
    weights = np.full(len(CHANNELS), 1./len(CHANNELS))
    for _ in range(150):
        terms = likelihood * weights
        votes = (terms / terms.sum(axis=1, keepdims=True)).sum(axis=0)
        next_weights = (votes + 3.) / (len(positions) + 3*len(CHANNELS))
        if np.max(np.abs(next_weights-weights)) < 1.e-8:
            weights = next_weights
            break
        weights = next_weights
    return dict(weights=weights.tolist(), probabilities=probabilities.tolist(), channels=list(CHANNELS))


def fuse(channels, model, *, protected=False):
    """Rank the union. Inputs are scorer-equivalent identities in original order."""
    if list(CHANNELS) != model['channels']:
        raise ValueError('Rank calibration and candidate channel names differ')
    parent = channels.get('parent', [])
    probability = np.asarray(model['probabilities'])
    weights = np.asarray(model['weights'])
    votes = {}
    for j, source in enumerate(CHANNELS):
        seen = set()
        for rank, identity in enumerate(channels.get(source, [])[:25], 1):
            if identity and identity not in seen:
                votes[identity] = votes.get(identity, 0.) + weights[j] * probability[j, rank]
                seen.add(identity)
    ranked = sorted(votes, key=lambda identity:-votes[identity])
    if not parent or not ranked:
        return dict(full=ranked[:25], cautious=ranked[:25], keep_first=ranked[:25])
    keep_first = [parent[0], *[k for k in ranked if k != parent[0]]][:25]
    best = ranked[0]
    confirmed = (not protected and sum(best in channels.get(k, [])[:5] for k in CHANNELS) >= 2
                 and votes[best] >= 1.5 * votes.get(parent[0], 0.))
    return dict(full=ranked[:25], cautious=ranked[:25] if confirmed else keep_first, keep_first=keep_first)


def agreed_tail(channels):
    """Move one well-supported candidate at most three slots, or admit one dual winner at six."""
    parent=list(channels.get('parent',[]))
    spectral=channels.get('library', [])[:3]
    documented=channels.get('documentation', [])[:3]
    if not parent or not spectral or not documented:
        return parent
    shared=[(max(i,documented.index(k)),i+documented.index(k),i,k) for i,k in enumerate(spectral)
            if k and k in documented]
    if not shared:
        return parent
    _,total,_,best=min(shared)
    # Zero-based sum 0 means a common winner. Two admits agreement at ranks
    # (1,3), (2,2) or (3,1) only when the parent already contains the candidate.
    if total>2 or best in parent[:2]:
        return parent
    if best in parent:
        old=parent.index(best)
        destination=max(2 if total==0 else 4,old-3)
        if old<=destination:
            return parent
        parent.pop(old)
    else:
        if total!=0:
            return parent
        destination=5
    parent.insert(min(len(parent),destination),best)
    return parent[:25]
