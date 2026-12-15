"""Rank a structural change by the fingerprint differences predicted from a measured spectrum pair."""
import numpy as np
from scipy import sparse

from .fingerprint_agreement import structure_bits


def standardize(values):
    values = np.asarray(values, dtype=float)
    return (values - np.median(values)) / max(float(np.std(values)), 1.e-6)


def pair_channels(candidates, pairs):
    """Compare changes in observed fingerprint evidence against the known reference chemistry."""
    bits = [structure_bits(s) for s in candidates]
    lengths = np.asarray([len(b) for b in bits])
    index = np.concatenate(bits)
    matrix = sparse.csr_matrix((np.ones(len(index), dtype=np.float32), index, np.r_[0, np.cumsum(lengths)]),
                               shape=(len(bits), 4096))
    channels = {k: np.zeros(len(bits)) for k in ('similarity', 'measured', 'substitute')}
    total = 0.
    for reference, cosine, query, measured, substitute in pairs:
        known = structure_bits(reference)
        if not len(known):
            continue
        weight = max(.01, cosine - .50) ** 2
        common = np.asarray(matrix[:, known].sum(axis=1)).ravel()
        changes = np.maximum(lengths + len(known) - 2 * common, 1.)
        t = common / np.maximum(lengths + len(known) - common, 1.)
        channels['similarity'] += weight * t
        for arm, reference_value in [('measured', measured), ('substitute', substitute)]:
            change = np.clip(query - reference_value, -6., 6.)
            channels[arm] += weight * ((matrix @ change - change[known].sum()) / np.sqrt(changes))
        total += weight
    if total:
        channels = {k: v / total for k, v in channels.items()}
    return channels


def paired_ranking(order, signals, first_protected):
    """Keep the two retrieval priors fixed across measured and substitute-spectrum comparisons."""
    n = len(order)
    prior = -np.log(np.arange(1., n + 1.))
    structural = prior + .50 * np.clip(standardize(signals['similarity']), -3., 3.)
    variants = {'parent': prior, 'structure': structural}
    for tag in ('measured', 'substitute'):
        variants[tag] = structural + .50 * np.clip(standardize(signals[tag]), -3., 3.)
    ranks = {}
    start = int(first_protected)
    for tag, values in variants.items():
        ix = np.argsort(-values[start:], kind='stable') + start
        ranks[tag] = list(order[:start]) + [order[j] for j in ix]
    return ranks
