"""Calibrate same-formula promotions using evidence from the scored pipeline."""
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


FEATURES = ['rank_penalty', 'main_gap', 'second_gap', 'fused_gap', 'ice_gap', 'gl_gap',
            'library_strength', 'prior_rank_gap', 'unscored_candidate']
PROMOTION_THRESHOLD = .67


@lru_cache(maxsize=40000)
def molecular_formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else ''


def rank_signal(value):
    rank = float(value)
    return -np.log2(rank) if 0 < rank <= 1000 else -10.


def stage_features(anchor, previous, evidence, max_rank=8):
    core = {mid: {r.smiles: r for r in group.itertuples(index=False)}
            for mid, group in evidence.groupby('molecule_id')}
    strength = evidence.groupby('molecule_id').library_max.max()
    rows = []
    for mid, guesses in anchor.items():
        if len(guesses) < 2:
            continue
        old = previous[mid]
        head = guesses[0]
        formula = molecular_formula(head)
        earlier = core.get(mid, {})
        head_evidence = earlier.get(head)
        earlier_head_rank = old.index(head) + 1 if head in old else 0
        for rank, rival in enumerate(guesses[1:max_rank], 2):
            if not formula or molecular_formula(rival) != formula:
                continue
            rival_evidence = earlier.get(rival)
            earlier_rival_rank = old.index(rival) + 1 if rival in old else 0

            def gap(key, transform):
                return transform(getattr(rival_evidence, key, 0.)) - transform(getattr(head_evidence, key, 0.))

            rows.append((mid, rank, np.log2(rank), gap('main_rank', rank_signal),
                         gap('engine2_rank', rank_signal), gap('prefusion_rank', rank_signal), gap('ice', float),
                         gap('gl', float), float(strength.get(mid, 0.)),
                         rank_signal(earlier_rival_rank) - rank_signal(earlier_head_rank),
                         int(rival_evidence is None) - int(head_evidence is None)))
    return pd.DataFrame(rows, columns=['molecule_id', 'rank', *FEATURES]).replace([np.inf, -np.inf], np.nan).fillna(0.)


def propose_promotions(features, model):
    if model['features'] != FEATURES:
        raise ValueError('Promotion model feature definitions differ from the fitted scorer')
    if features.empty:
        return pd.DataFrame(columns=['molecule_id', 'rank', 'probability'])
    candidates = features[['molecule_id', 'rank']].copy()
    standardized = (features[FEATURES].to_numpy() - model['mean']) / model['scale']
    logit = standardized @ np.asarray(model['coefficients']) + model['intercept']
    candidates['probability'] = 1. / (1. + np.exp(-np.clip(logit, -80., 80.)))
    candidates = candidates.loc[candidates.probability >= model['threshold']]
    return candidates.sort_values(['probability', 'rank'], ascending=[False, True]).drop_duplicates('molecule_id')
