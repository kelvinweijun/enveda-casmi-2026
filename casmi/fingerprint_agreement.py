"""Compare structure fingerprints with spectrum predictions across distinct acquisition conditions."""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from scipy.special import expit, logit
import torch
from torch.nn import functional as nnf

from .catalogue_evidence import ordered_guesses, scoring_order

MODEL_SHA = '2aad3086bcbb8adaf5cd354d7c608fd9fdf5e1139d3432f4da04c86f1c37e2fd'
ADDUCT_ORDER = ('[M+H]+','[M+NH4]+','[M-H2O+H]+','[M-2H2O+H]+','[M+Na]+','[M+K]+',
                '[M-H]-','[M-H2O-H]-','[M+CH2O2-H]-','[M+Cl]-')
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def spectrum_input(row):
    mz = np.asarray(row.ms2_mzs, dtype=float)
    intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz>0) & (intensity>0)
    mz, intensity = mz[valid], intensity[valid]
    if intensity.size:
        keep = (intensity >= .01 * intensity.max()) & (mz <= row.precursor_mz+2.)
        mz, intensity = mz[keep], intensity[keep]
    if len(mz) > 64:
        indices = np.argpartition(-intensity,64)[:64]
        mz, intensity = mz[indices], intensity[indices]
    values = np.sqrt(intensity)
    values = values/max(np.linalg.norm(values),1e-12)
    vector = np.zeros(1512,np.float32)
    for offset, size, coordinates in [(0,1000,mz),(1000,500,row.precursor_mz-mz)]:
        bins = coordinates.astype(np.int32)
        keep = (bins>=0) & (bins<size)
        vector[offset:offset+size] = np.bincount(bins[keep],weights=values[keep],minlength=size)
    if row.adduct in ADDUCT_ORDER:
        vector[1500+ADDUCT_ORDER.index(row.adduct)] = 1.
    energies = np.asarray(row.collision_energy_ev,dtype=float).reshape(-1)
    energies = energies[np.isfinite(energies)]
    energy = float(energies.mean()) if len(energies) else 0.
    vector[-2:] = (energy/100., row.precursor_mz/1000.)
    return vector, (row.adduct, round(energy/5.)), len(mz)>=3


@torch.inference_mode()
def condition_predictions(query, model_path, device='cpu'):
    with Path(model_path).open('rb') as data:
        if hashlib.file_digest(data,'sha256').hexdigest()!=MODEL_SHA:
            raise ValueError('Unexpected fingerprint checkpoint')
    model = torch.load(model_path, weights_only=True, map_location='cpu', mmap=True)
    cfg = model['cfg']
    if (model['d_in'],cfg['hidden'],cfg['n_bits'],cfg['layers']) != (1512,2048,4096,2):
        raise ValueError('Fingerprint projection shape changed')
    state = {k:v.to(device) for k,v in model['state'].items()}
    prior = np.asarray(model['prior'],np.float64)[:4096].clip(.001,.999)
    encoded = [spectrum_input(row) for row in query.itertuples(index=False)]
    inputs = np.stack([e[0] for e in encoded])
    outputs = []
    for start in range(0,len(query),128):
        x = torch.from_numpy(inputs[start:start+128]).to(device)
        h = nnf.linear(x,state['f.0.weight'],state['f.0.bias'])
        for block in (1,2):
            prefix=f'f.{block}.f.'
            norm=nnf.layer_norm(h,(2048,),state[prefix+'0.weight'],state[prefix+'0.bias'])
            h=h+nnf.gelu(nnf.linear(norm,state[prefix+'1.weight'],state[prefix+'1.bias']))
        h=nnf.layer_norm(h,(2048,),state['f.3.weight'],state['f.3.bias'])
        outputs.append(nnf.linear(h,state['f.4.weight'],state['f.4.bias'])[:,:4096].clamp(-8,8).cpu().numpy())
    logits = np.concatenate(outputs)
    # Replicates of one adduct/energy combination contribute one structural vote.
    table = pd.DataFrame({'mid':query.molecule_id.to_numpy(),'condition':[e[1] for e in encoded],
                          'use':[e[2] for e in encoded],'row':np.arange(len(query))})
    conditions = {}
    for (mid,_),rows in table.loc[table.use].groupby(['mid','condition'],sort=False):
        posterior = .70*expit(logits[rows.row.to_numpy()].mean(axis=0))+.30*prior
        llr = (logit(posterior)-logit(prior))*(prior/(prior+.0002414657))
        conditions.setdefault(mid,[]).append(llr.astype(np.float32))
    return {mid:np.stack(v) for mid,v in conditions.items()}


@lru_cache(maxsize=30000)
def structure_bits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.empty(0,np.int32)
    return np.asarray(MORGAN.GetFingerprint(mol).GetOnBits(),dtype=np.int32)


def score_candidates(candidates, query, model_path, *, with_control=False, device='cpu'):
    conditions = condition_predictions(query,model_path,device)
    polarity = query.groupby('molecule_id').ionization_mode.agg(lambda s:tuple(sorted(set(s))))
    masses = query.groupby('molecule_id').precursor_mz.median()
    parts = []
    for mid, rows in candidates.groupby('molecule_id',sort=False):
        bits = [structure_bits(s) for s in rows.smiles]
        indices = np.concatenate(bits)
        indptr = np.r_[0,np.cumsum([len(b) for b in bits])]
        fp = sparse.csr_matrix((np.ones(len(indices),dtype=np.float32),indices,indptr),shape=(len(rows),4096))
        part = rows[['molecule_id','inchikey14']].copy()
        donors = {'':mid}
        if with_control:
            other = [key for key in conditions if key!=mid and polarity.at[key]==polarity.at[mid]]
            donors['_control'] = min(other,key=lambda key:abs(masses.at[key]-masses.at[mid])) if other else None
        for suffix, donor in donors.items():
            if donor not in conditions:
                part['fingerprint'+suffix] = part['agreement'+suffix] = 0.
                continue
            scores = fp @ conditions[donor].T
            spread = np.maximum(1.,scores.std(axis=0,keepdims=True))
            normalized = np.clip((scores-scores.mean(axis=0,keepdims=True))/spread,-4.,4.)
            mean = normalized.mean(axis=1)
            part['fingerprint'+suffix] = mean
            part['agreement'+suffix] = .7*mean+.3*np.quantile(normalized,.25,axis=1)
        parts.append(part)
    return pd.concat(parts,ignore_index=True)


def fuse(features, predictions, channel='agreement'):
    order = scoring_order(features).merge(predictions[['molecule_id','inchikey14',channel]],
                                          on=['molecule_id','inchikey14'],validate='one_to_one')
    if len(order) != len(features) or len(order) != len(predictions):
        raise ValueError('Fingerprint and catalogue candidate identities must match')
    # High-quality direct matches retain their first guess. Else compare the evidence
    # from acquired spectra with independently predicted structural fingerprints.
    head = order.drop_duplicates('molecule_id')
    anchor = set(zip(head.loc[head.reference.ge(1.2),'molecule_id'],head.loc[head.reference.ge(1.2),'inchikey14']))
    order['protect'] = [(m,k) in anchor for m,k in zip(order.molecule_id,order.inchikey14)]
    order['evidence'] += 1.1*order[channel]
    order = order.sort_values(['protect','evidence','error','smiles'],ascending=[False,False,True,True],kind='stable')
    return ordered_guesses(order)


def reference_margin_fusion(features, predictions, channel='agreement'):
    """Protect a reference hit when it separates from competing structures or has spectral corroboration."""
    base = scoring_order(features)
    order = base.merge(predictions[['molecule_id','inchikey14',channel]],
                       on=['molecule_id','inchikey14'],validate='one_to_one')
    if len(order) != len(base) or len(order) != len(predictions):
        raise ValueError('Fingerprint and catalogue candidate identities must match')
    head = order.drop_duplicates('molecule_id').set_index('molecule_id')
    leading = order.inchikey14.eq(order.molecule_id.map(head.inchikey14))
    competing = order.loc[~leading].groupby('molecule_id').reference.max().reindex(head.index).fillna(0.)
    margin = head.reference - competing
    # An isolated strong hit survives. A weaker or shared reference also needs
    # the independently predicted fingerprint to favor the original structure.
    trust = ((head.reference.ge(4.) & margin.ge(2.)) |
             (head.reference.ge(1.2) & margin.ge(.75) & head[channel].ge(0.)))
    order['protect'] = leading & order.molecule_id.isin(head.index[trust])
    # Correlated library matches offer less evidence when the structure's own
    # fingerprint contradicts that assignment.
    shared = np.minimum(order.reference,order.molecule_id.map(competing))
    order['evidence'] += 1.1*order[channel] - .5*shared*np.clip(-order[channel],0.,1.)
    order.sort_values(['protect','evidence','error','smiles'],ascending=[False,False,True,True],
                      kind='stable',inplace=True)
    return ordered_guesses(order)
