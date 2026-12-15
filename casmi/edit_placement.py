"""Combine independently generated structural hypotheses with a competition candidate list."""
from functools import lru_cache

import numpy as np
from rdkit import Chem

from .chemistry import metric_key_cached


@lru_cache(maxsize=100000)
def raw_key(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else ''


def evidence(anchor, generated, key=metric_key_cached, with_support=True):
    """Score existing candidates and resolve the best three genuinely additional scorer identities."""
    support = np.zeros(len(anchor))
    if generated is None or not len(generated):
        return support, []
    raw_anchor = {}
    for i, s in enumerate(anchor):
        raw_anchor.setdefault(raw_key(s), []).append(i)
    existing = None
    additions = []
    for row in generated.itertuples(index=False):
        if not with_support and len(additions)==3:
            break
        score = float(row.score)
        if score < .25:
            break
        raw = raw_key(row.smiles)
        if not raw:
            continue
        matched = False
        for i in raw_anchor.get(raw, ()):
            identity = key(row.smiles)
            if identity and identity == key(anchor[i]):
                support[i] = max(support[i], score)
                matched = True
        if matched or len(additions) == 3:
            continue
        if existing is None:
            existing = {key(s) for s in anchor}
        identity = key(row.smiles)
        if identity and identity not in existing:
            additions.append(row.smiles)
            existing.add(identity)
    return support, additions


def apply(anchor, support, additions, lock, boost, tail):
    answer = list(anchor)
    if boost and len(anchor) > lock:
        end = min(8, len(answer))
        ranks = np.arange(1, end - lock + 1)
        utility = boost * np.maximum(0., support[lock:end] - .2) - np.log2(ranks)
        winner = lock + int(np.argmax(utility))
        if winner > lock:
            answer.insert(lock, answer.pop(winner))
    if tail and additions:
        # Replace only the last requested slots of a full list. Short lists may grow to 25.
        answer = (answer[:25 - len(additions)] + list(additions))[:25]
    return answer


def fused_proposals(parents, scores):
    mixed = parents.merge(scores[['molecule_id','smiles','analogue']], on=['molecule_id','smiles'],
                          how='left', validate='one_to_one')
    if mixed.analogue.isna().any():
        raise ValueError('Every generated structure must have a forward score')
    mixed['reference_score'] = mixed.score
    mixed['score'] = mixed.score + .20 * mixed.analogue
    return mixed.sort_values(['molecule_id','score','smiles'], ascending=[True,False,True])


def early_probability(mixed, model):
    if mixed is None or mixed.empty:
        return 0.
    first = mixed.iloc[0]
    second = mixed.score.iat[1] if len(mixed) > 1 else 0.
    feature = np.array([first.score,first.score-second,
                        np.log1p(np.isclose(mixed.score,first.score,atol=1e-7,rtol=0.).sum()),
                        np.log1p(first.supporting_parents),np.log1p(len(mixed))])
    logit = (feature - model['mean']) / model['scale'] @ np.array(model['coef']) + model['bias']
    return float(1 / (1 + np.exp(-np.clip(logit,-80,80))))


def apply_fused(anchor, original, mixed, model, lock, boost, tail, key=metric_key_cached,
                validation_probability=None):
    if original is None or mixed is None or mixed.empty:
        return list(anchor), False
    support = evidence(anchor,original,key)[0] if boost else np.zeros(len(anchor))
    _, additions = evidence(anchor,mixed.loc[mixed.reference_score.ge(.25)],key,with_support=False)
    answer = apply(anchor, support, additions, lock, boost, tail)
    winner = mixed.smiles.iat[0]
    if model['threshold'] is not None and winner in additions and winner in answer:
        p = early_probability(mixed,model) if validation_probability is None else validation_probability
        if p >= model['threshold']:
            answer.remove(winner)
            answer.insert(1,winner)
            return answer, True
    return answer, False
