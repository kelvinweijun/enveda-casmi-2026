"""Arbitrate same-formula alternatives using their distinguishing bits and observed fragments."""
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from .fingerprint_agreement import structure_bits
from .fragment_evidence import fragment_signature, score_candidates


@lru_cache(maxsize=6000)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def bit_contrast(head, challenger, acquisitions):
    """Use only the fingerprint bits that distinguish the two actual isomers."""
    first, second = structure_bits(head), structure_bits(challenger)
    gained = np.setdiff1d(second, first, assume_unique=True)
    lost = np.setdiff1d(first, second, assume_unique=True)
    if len(gained) + len(lost) < 4 or not len(acquisitions):
        return -np.inf
    contrast = acquisitions[:,gained].sum(axis=1) - acquisitions[:,lost].sum(axis=1)
    # A single outlying energy should not dominate the decision.
    return float(np.quantile(contrast,.25) / np.sqrt(len(gained) + len(lost)))


def donor_spectra(query):
    """Match substitute observations by adduct, instrument and precursor within the panel."""
    major = (query.groupby(['molecule_id','adduct','instrument_type'],dropna=False)
             .agg(scans=('precursor_mz','size'), mass=('precursor_mz','median')).reset_index()
             .sort_values(['scans','adduct','instrument_type'],ascending=[False,True,True],kind='stable')
             .drop_duplicates('molecule_id').set_index('molecule_id'))
    match = {}
    for mid, row in major.iterrows():
        others = major.loc[(major.index != mid) & major.adduct.eq(row.adduct)]
        exact = others.loc[others.instrument_type.eq(row.instrument_type)]
        if not exact.empty:
            others = exact
        if not others.empty:
            match[mid] = (others.mass-row.mass).abs().idxmin()
    return match


def comparisons(anchors, query, projections, protected=(), with_control=False):
    """Score reported candidates independently of ground truth or validation ranks."""
    records = []
    scans = {m:list(g.itertuples(index=False)) for m,g in query.groupby('molecule_id')}
    controls = donor_spectra(query) if with_control else {}
    for number,(mid,order) in enumerate(anchors.items()):
        if number % 32 == 0:
            fragment_signature.cache_clear()
        if len(order) < 2 or mid in protected:
            continue
        parent = formula(order[0])
        slots = [r for r,s in enumerate(order[:5]) if parent and formula(s) == parent]
        if len(slots) < 2:
            continue
        structures = [order[r] for r in slots]
        inputs = [('observed', mid)]
        if mid in controls:
            inputs.append(('donor',controls[mid]))
        for channel, source in inputs:
            if source not in projections:
                continue
            features, supported, count = score_candidates(structures, scans[source])
            if not count or not supported[0]:
                continue
            for pos,slot in enumerate(slots[1:],1):
                if not supported[pos]:
                    continue
                records.append((mid,slot+1,channel,bit_contrast(order[0],order[slot],projections[source]),
                                features[pos,3]-features[0,3], features[pos,6]-features[0,6],count))
    return pd.DataFrame(records,columns=['molecule_id','rank','channel','bit_gap','distinctive_gap','coverage_gap','scans'])


def decisions(pairs, channel='observed'):
    eligible = pairs.loc[(pairs.channel == channel) & (pairs.bit_gap >= 1.)
                         & (pairs.distinctive_gap >= .03) & (pairs.coverage_gap >= .025)].copy()
    # The two evidence sources must both support the winner. Prefer the lower
    # existing rank when two isomers have the same combined advantage.
    eligible['strength'] = np.minimum(eligible.bit_gap/2.,eligible.distinctive_gap/.06)
    strongest = (eligible.sort_values(['strength','rank'],ascending=[False,True],kind='stable')
                 .drop_duplicates('molecule_id'))
    return strongest.set_index('molecule_id')['rank'].to_dict()


def apply(anchors, promotions):
    result = dict(anchors)
    for mid,rank in promotions.items():
        order = anchors[mid]
        result[mid] = [order[rank-1],*order[:rank-1],*order[rank:]]
    return result


def rank_tail(anchors, projections, sources=None, *, candidate_scores=None):
    """Compare isomers in ranks 2–12, retaining the first guess and each formula's slots."""
    from .pubchem_spectral_search import score_matrix
    ranked = {}
    for mid,order in anchors.items():
        donor = mid if sources is None else sources.get(mid)
        result = list(order)
        if donor in projections and len(order)>2:
            stop = min(12,len(order))
            if candidate_scores is None:
                scores = score_matrix([structure_bits(s) for s in order[:stop]],projections[donor])
            else:
                scores = candidate_scores(order[:stop],projections[donor])
            valid = np.isfinite(scores)
            spread = max(.5,np.std(scores[valid])) if valid.any() else 1.
            positions = {}
            for i in range(1,stop):
                composition = formula(order[i])
                if valid[i] and composition:
                    positions.setdefault(composition,[]).append(i)
            for slots in positions.values():
                # A challenger must overcome the incumbent's log-rank advantage.
                # The unit of spectral evidence is one within-query standard deviation.
                by_evidence = sorted(slots,key=lambda i:-np.log(i+1.)+.45*scores[i]/spread,reverse=True)
                for i,j in zip(slots,by_evidence):
                    result[i] = order[j]
        ranked[mid] = result
    return ranked
