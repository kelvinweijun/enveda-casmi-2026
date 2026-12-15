"""Use measured neutral losses and natural-product parents to search unlisted one-step derivatives."""
from functools import partial

import numpy as np
import pandas as pd

from .catalogue_evidence import molecule_masses
from .compact_spectral import score_model
from .fragment_differences import encode_spectra
from .spectral_edits import PATTERNS, enumerate_products


def loss_support(scans, delta):
    if delta <= 0:
        return 0.
    support = []
    for r in scans.itertuples(index=False):
        if r.adduct not in ('[M+H]+','[M-H]-'):
            continue
        mz = np.asarray(r.ms2_mzs, float)
        intensity = np.asarray(r.ms2_normalized_intensities, float)
        peaks = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz < r.precursor_mz-1.5)
        if not peaks.any():
            continue
        close = peaks & (np.abs(r.precursor_mz-mz-delta) <= max(.015, r.precursor_mz*15e-6))
        if close.any():
            support.append(float(np.sqrt(intensity[close].max()/intensity[peaks].max())))
    return max(support, default=0.)


def candidate_parents(query, natural):
    catalog = natural.sort_values('mass', kind='stable')
    masses = catalog.mass.to_numpy()
    targets = molecule_masses(query)
    frames = []
    for mid, scans in query.groupby('molecule_id', sort=False):
        if mid not in targets:
            continue
        target = targets[mid]
        tol = max(.004, target*15e-6)
        for method, (_,delta,_) in enumerate(PATTERNS):
            lo = np.searchsorted(masses,target-delta-tol)
            hi = np.searchsorted(masses,target-delta+tol,side='right')
            if lo == hi:
                continue
            part = catalog.iloc[lo:hi].assign(error=np.abs(masses[lo:hi]-target+delta)/tol)
            part = part.sort_values(['prior','error','smiles'],ascending=[False,True,True],kind='stable')
            part = part.drop_duplicates('inchikey14').head(8)
            frames.append(part.assign(molecule_id=mid,method=method,loss=loss_support(scans,delta)))
    columns = ['molecule_id','method','smiles','inchikey14','prior','error','loss']
    return pd.concat(frames,ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)


def virtual_candidates(query, natural, weights, *, control=False, device='cpu'):
    parents = candidate_parents(query,natural)
    columns = ['molecule_id','smiles','parent_score','parents','loss']
    if parents.empty:
        return pd.DataFrame(columns=columns+['channel'])
    score = partial(score_model, encoder=encode_spectra, device=device)
    pools = parents.drop_duplicates(['molecule_id','smiles']).groupby('molecule_id').smiles.agg(list).to_dict()
    scored = score(pools,query,weights,with_control=control)
    parents = parents.merge(scored[['molecule_id','smiles','eligible','analogue','control']],
                            on=['molecule_id','smiles'],validate='many_to_one')
    proposals = []
    channels = ['analogue','control'] if control else ['analogue']
    for channel in channels:
        # The placebo substitutes a real spectrum from another molecule and removes the measured loss evidence.
        observed_loss = parents.loss if channel == 'analogue' else 0.
        evidence = 2.*parents[channel].where(parents.eligible,0.) + .24*parents.prior + .55*observed_loss - .18*parents.error
        ordered = parents.assign(evidence=evidence).sort_values(['evidence','smiles'],ascending=[False,True],kind='stable')
        chosen = ordered.groupby(['molecule_id','method'],sort=False).head(3)
        records = []
        for r in chosen.itertuples(index=False):
            products = enumerate_products(r.smiles, r.method)
            support = r.evidence-.18*np.log1p(len(products))
            for product in products:
                records.append((r.molecule_id,product,support,r.inchikey14,r.loss if channel=='analogue' else 0.))
        if not records:
            continue
        table = pd.DataFrame(records,columns=['molecule_id','smiles','support','parent','loss'])
        grouped = table.groupby(['molecule_id','smiles'],sort=False).agg(
            parent_score=('support','max'),parents=('parent','nunique'),loss=('loss','max')).reset_index()
        grouped['parent_score'] += .25*np.log(grouped.parents)
        grouped.sort_values(['parent_score','smiles'],ascending=[False,True],kind='stable',inplace=True)
        proposals.append(grouped.groupby('molecule_id',sort=False).head(150).assign(channel=channel))
    return pd.concat(proposals,ignore_index=True) if proposals else pd.DataFrame(columns=columns+['channel'])


def order_products(query, candidates, weights, *, device='cpu'):
    if candidates.empty:
        return candidates.copy()
    pools = candidates.drop_duplicates(['molecule_id','smiles']).groupby('molecule_id').smiles.agg(list).to_dict()
    compare = 'control' in set(candidates.channel)
    scored = score_model(pools,query,weights,encoder=encode_spectra,with_control=compare,device=device)
    result = candidates.merge(scored[['molecule_id','smiles','eligible','analogue','control']],
                              on=['molecule_id','smiles'],validate='many_to_one')
    channel = np.where(result.channel.eq('analogue'),result.analogue,result.control)
    result['evidence'] = np.where(result.eligible,3.*channel,0.) + .7*result.parent_score
    return result.sort_values(['evidence','smiles'],ascending=[False,True],kind='stable')
