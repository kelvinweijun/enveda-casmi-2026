"""Generate same-formula candidates by relocating a single substituent."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem

from .scoring_identity import connectivity
from .shortlist_ranking import molecular_formula


def site_class(atom):
    return (atom.GetAtomicNum(), atom.GetIsAromatic(), atom.GetHybridization(),
            atom.GetFormalCharge(), atom.IsInRing())


@lru_cache(maxsize=8192)
def relocate(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 7 <= mol.GetNumAtoms() <= 65 or Chem.GetFormalCharge(mol):
        return ()
    if len(Chem.GetMolFrags(mol)) != 1:
        return ()
    Chem.RemoveStereochemistry(mol)
    initial = Chem.MolToSmiles(mol)
    formula = molecular_formula(initial)
    distance = Chem.GetDistanceMatrix(mol)
    products = {}
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
        side, core = sorted(Chem.GetMolFrags(cut), key=len)
        if len(side) > 14 or len(core) < max(6, .65 * mol.GetNumAtoms()):
            continue
        origin, tag = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if origin in side:
            origin, tag = tag, origin
        old = mol.GetAtomWithIdx(origin)
        if old.GetAtomicNum() not in (6, 7, 8):
            continue
        for site in core:
            node = mol.GetAtomWithIdx(site)
            if site == origin or not node.GetTotalNumHs() or site_class(node) != site_class(old):
                continue
            separation = int(distance[origin, site])
            if separation > 6:
                continue
            trial = Chem.RWMol(mol)
            trial.RemoveBond(origin, tag)
            trial.AddBond(site, tag, Chem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(trial)
            except (RuntimeError, ValueError):
                continue
            candidate = Chem.MolToSmiles(trial, isomericSmiles=False)
            if candidate != initial and molecular_formula(candidate) == formula:
                products[candidate] = min(products.get(candidate, separation), separation)
    return tuple(sorted(products.items(), key=lambda row: (row[1], row[0])))


def propose(anchor, parent_limit=5, limit=96):
    """Prioritize independent support and short relocations within the leading formula."""
    if not anchor:
        return []
    formula = molecular_formula(anchor[0])
    if not formula:
        return []
    original = {connectivity(smiles) for smiles in anchor}
    parents = set()
    proposals = defaultdict(list)
    for rank, parent in enumerate(anchor[:parent_limit], 1):
        if molecular_formula(parent) != formula:
            continue
        key = connectivity(parent)
        if not key or key in parents:
            continue
        parents.add(key)
        for smiles, separation in relocate(parent):
            proposals[smiles].append((rank, separation))
    order = sorted(proposals.items(), key=lambda item: (-len(item[1]), min(item[1]), item[0]))
    distinct = []
    for smiles, sources in order:
        identity = connectivity(smiles)
        if identity and identity not in original:
            rank, distance = min(sources)
            distinct.append((smiles, rank, distance, len(sources)))
            original.add(identity)
            if len(distinct) == limit:
                break
    return distinct


def proposal_rows(anchor):
    moves = [(mid, *move) for mid, guesses in anchor.items() for move in propose(guesses)]
    rows = pd.DataFrame(moves, columns=['molecule_id', 'smiles', 'parent_rank', 'distance', 'parents'])
    return add_prior(rows)


def add_prior(rows):
    return rows.assign(prior=.55 * np.log2(rows.parents + 1) - .25 * np.log2(rows.parent_rank) - .08 * rows.distance)


def rank_with_ridge(rows, query, weights, with_control=False):
    from .forward_spectrum import score_model

    candidates = rows.groupby('molecule_id', sort=False).smiles.agg(list).to_dict()
    scores = score_model(candidates, query, weights, with_control=with_control)
    combined = rows.merge(scores[['molecule_id', 'smiles', 'eligible', 'analogue', 'control']],
                          on=['molecule_id', 'smiles'], validate='one_to_one')
    if len(combined) != len(rows):
        raise ValueError('Some positional isomers lack a ridge score')
    combined = combined.loc[combined.eligible].copy()
    rank = combined.groupby('molecule_id', sort=False)[['prior', 'analogue', 'control']].rank(pct=True)
    combined['spectrum'] = .40 * rank.prior + .60 * rank.analogue
    if with_control:
        combined['placebo'] = .40 * rank.prior + .60 * rank.control
    return combined
