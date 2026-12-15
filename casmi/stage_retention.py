"""Carry a corroborated early candidate across the virtual-product overlay."""
from .scoring_identity import connectivity
from .shortlist_ranking import molecular_formula


def retain_candidates(anchor, previous, evidence):
    """Restore at most one absent candidate at rank two while protecting the incumbent head."""
    if set(anchor) != set(previous):
        raise ValueError('Earlier and final ranks must cover the same molecules')
    supported = evidence.loc[evidence.main_rank.eq(1) & evidence.prefusion_rank.eq(1)
                             & evidence.ice.ge(.25) & evidence.gl.ge(.50)]
    supported = supported.sort_values(['gl', 'ice', 'smiles'], ascending=[False, False, True])
    ranked = {m: list(guesses) for m, guesses in anchor.items()}
    added = set()
    for mid, candidates in supported.groupby('molecule_id', sort=False):
        guesses = anchor.get(mid)
        if not guesses or all(s in guesses for s in candidates.smiles):
            continue
        old = {connectivity(s) for s in previous[mid]}
        current = {connectivity(s) for s in guesses}
        formula = molecular_formula(guesses[0])
        if not formula:
            continue
        for smiles in candidates.smiles:
            identity = connectivity(smiles)
            if identity and identity in old - current and molecular_formula(smiles) == formula:
                ranked[mid] = (guesses[:1] + [smiles] + guesses[1:])[:25]
                added.add(mid)
                break
    return ranked, added
