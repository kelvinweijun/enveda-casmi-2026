"""Compare the same ion at low and high collision energy for structure ranking."""
import numpy as np
import pandas as pd
from scipy import sparse

from .analogue_neighborhood import encode_spectra
from .isomer_contrasts import representation
from .structural_properties import ADDUCT, spectral_matrix


def scalar_energy(values):
    if values is None:
        return np.nan
    a = np.atleast_1d(np.asarray(values,dtype=float))
    if not len(a) or not np.isfinite(a).all() or np.ptp(a) > .01 or not 5. <= a[0] <= 150.:
        return np.nan
    return float(a[0])


def choose_pairs(rows):
    """Use two actual energy settings from the same molecule, instrument and adduct."""
    rows = rows.loc[rows.ev.notna() & rows.num_peaks.ge(4) & rows.adduct.isin(ADDUCT.values())].copy()
    rows['quality'] = rows.num_peaks.clip(upper=64) - .015*(rows.num_peaks-64).abs()
    key = ['molecule_id','adduct','instrument_type']
    rows = rows.sort_values([*key,'ev','quality','row'],ascending=[True,True,True,True,False,True],kind='stable')
    rows = rows.drop_duplicates([*key,'ev'])
    low = rows.drop_duplicates(key).set_index(key)
    high = rows.drop_duplicates(key,keep='last').set_index(key)
    result = pd.DataFrame(dict(low=low.row,high=high.row,lo_ev=low.ev,hi_ev=high.ev)).reset_index()
    result = result.loc[result.hi_ev.sub(result.lo_ev).ge(15.)].copy()
    result['width'] = result.hi_ev-result.lo_ev
    return result.sort_values(['width','instrument_type'],ascending=[False,True],kind='stable').drop_duplicates(['molecule_id','adduct'])


def design(low, high, bins, interval):
    lo,hi = spectral_matrix(low,bins),spectral_matrix(high,bins)
    mean = ((lo+hi)*.5).tocsr()
    gain = np.clip(30./np.asarray(interval),.5,2.).astype(np.float32)
    change = (hi-lo).multiply(gain[:,None]).tocsr()
    return mean,change


def input_matrix(mean,change,arm):
    if arm=='mean':
        return mean
    if arm not in ('ordered','reversed'):
        raise ValueError('Unknown energy contrast')
    return sparse.hstack([mean,change if arm=='ordered' else -change],format='csr')


def project(matrix,model):
    return matrix @ model['spectral_axis'] - model['spectral_center'] @ model['spectral_axis']


def query_pairs(q,models):
    q = q.reset_index(drop=True)
    meta = q[['molecule_id','adduct','instrument_type']].copy()
    meta['row'] = np.arange(len(q))
    meta['ev'] = q.collision_energy_ev.map(scalar_energy)
    meta['num_peaks'] = q.ms2_mzs.map(len)
    meta['instrument_type'] = meta.instrument_type.fillna('unknown')
    pairs = choose_pairs(meta)
    views = {}
    columns = ['ms2_mzs','ms2_normalized_intensities','precursor_mz']
    for mode, adduct in ADDUCT.items():
        rows = pairs.loc[pairs.adduct.eq(adduct)]
        if rows.empty:
            continue
        low = encode_spectra(q.loc[rows.low,columns].itertuples(index=False,name=None))
        high = encode_spectra(q.loc[rows.high,columns].itertuples(index=False,name=None))
        model = models[mode]['ordered']
        mean,change = design(low,high,model['bins'],rows.width)
        valid = (np.diff(spectral_matrix(low,model['bins']).indptr)>=3) & (np.diff(spectral_matrix(high,model['bins']).indptr)>=3)
        for arm in ('mean','ordered','reversed'):
            current = models[mode]['mean' if arm=='mean' else 'ordered']
            y = project(input_matrix(mean,change,arm),current)
            for i,mid in enumerate(rows.molecule_id):
                if valid[i]:
                    views.setdefault(mid,{}).setdefault(arm,[]).append((mode,y[i]))
    return views


def scores(smiles,views,models,arm):
    Y = np.stack([representation(s,'atom_pair') for s in smiles])
    contributions = []
    for mode, vec in views.get(arm,[]):
        model = models[mode]['mean' if arm=='mean' else 'ordered']
        contributions.append((Y @ model['structural_axis']) @ vec * float(model['temperature']))
    return np.mean(contributions,axis=0) if contributions else np.zeros(len(smiles))
