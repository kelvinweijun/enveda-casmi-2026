"""Retrieve additional mass-compatible structures from ChEMBL and the selected-source PubChem tier."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .catalogue_evidence import build_features, molecule_masses, ordered_guesses, rank, scoring_order


class ArrayReader(pickle.Unpickler):
    """The public metadata contains Python containers and NumPy arrays."""
    def find_class(self, module, name):
        if module=='numpy' and name in ('dtype','ndarray'):
            return getattr(np,name)
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('_reconstruct','scalar'):
            from numpy.core import multiarray
            return getattr(multiarray,name)
        if module in ('numpy.core.numeric','numpy._core.numeric') and name=='_frombuffer':
            from numpy.core import numeric
            return numeric._frombuffer
        raise pickle.UnpicklingError(f'Unsupported metadata class {module}.{name}')


def windows(masses, targets):
    permutation=None
    if np.any(masses[1:] < masses[:-1]):
        permutation=np.argsort(masses,kind='stable')
        masses=masses[permutation]
    for mid,target in targets.items():
        tolerance=max(.004,target*15e-6)
        start=np.searchsorted(masses,target-tolerance)
        stop=np.searchsorted(masses,target+tolerance,side='right')
        if start<stop:
            indices=np.arange(start,stop) if permutation is None else permutation[start:stop]
            yield mid,indices,np.abs(masses[start:stop]-target)/tolerance


def source_candidates(query, chembl, pubchem=None):
    targets=molecule_masses(query)
    output=[]
    fields=['inchikey14','smiles','monoisotopic_mass']
    # Batch the fingerprints out of the read. The complete ChEMBL structures need not be resident in RAM.
    for batch in pq.ParquetFile(chembl).iter_batches(columns=fields,batch_size=100000):
        data=batch.to_pandas()
        for mid,idx,error in windows(data.monoisotopic_mass.to_numpy(),targets):
            part=data.iloc[idx][['inchikey14','smiles']].assign(error=error,prior=-.05,molecule_id=mid)
            output.append(part.assign(origin='chembl'))
    if pubchem is not None:
        directory=Path(pubchem)
        masses=np.load(directory/'tier2_mass.npy',mmap_mode='r',allow_pickle=False)
        with (directory/'tier2_meta.pkl').open('rb') as f:
            meta=ArrayReader(f).load()
        fields=('keys','smiles','group')
        if not isinstance(meta,dict) or not all(c in meta and len(meta[c])==len(masses) for c in fields):
            keys=list(meta)[:10] if isinstance(meta,dict) else type(meta).__name__
            raise ValueError(f'Unexpected PubChem structure fields {keys}')
        for mid,idx,error in windows(masses,targets):
            entries=[]
            for i,delta in zip(idx,error):
                key,smi,group=(meta[c][int(i)] for c in fields)
                if isinstance(smi,bytes):
                    smi=smi.decode('ascii')
                if isinstance(key,bytes):
                    key=key.decode('ascii')
                group=int(group)
                # Source membership supplies a prior without relying on depositor descriptions.
                prior=-.30+.85*bool(group&1)+.30*bool(group&2)+.08*bool(group&4)
                entries.append((mid,str(key)[:14],smi,float(delta),prior,'pubchem'))
            output.append(pd.DataFrame(entries,columns=['molecule_id','inchikey14','smiles','error','prior','origin']))
    if not output:
        return pd.DataFrame(columns=['molecule_id','inchikey14','smiles','error','prior','origin'])
    merged=pd.concat(output,ignore_index=True).dropna(subset=['smiles','inchikey14'])
    merged.sort_values(['molecule_id','prior','error','smiles'],ascending=[True,False,True,True],kind='stable',inplace=True)
    return merged.drop_duplicates(['molecule_id','inchikey14']).reset_index(drop=True)


def additional_features(query, candidates, incumbent, models, literature):
    identity = ['molecule_id', 'inchikey14']
    fresh = ~pd.MultiIndex.from_frame(candidates[identity]).isin(pd.MultiIndex.from_frame(incumbent[identity]))
    rows = candidates.loc[fresh].groupby('molecule_id', sort=False).head(1200)
    if rows.empty:
        return incumbent.iloc[:0].assign(origin=pd.Series(dtype=str))
    products = pd.DataFrame(columns=['molecule_id', 'smiles', 'score'])
    groups = list(rows.groupby('molecule_id', sort=False).indices.values())
    parts = []
    for pos in range(0, len(groups), 24):
        block = rows.iloc[np.concatenate(groups[pos:pos + 24])]
        scans = query.loc[query.molecule_id.isin(block.molecule_id)]
        part = build_features(scans, block, pd.DataFrame(), products, models)
        part = part.merge(block[identity + ['origin']], on=identity, validate='one_to_one')
        part['literature'] = part.inchikey14.map(literature).fillna(0.)
        part['prior'] += part.literature
        parts.append(part)
        print('Broader catalogue scored', min(pos + 24, len(groups)), 'of', len(groups), 'queries', flush=True)
    return pd.concat(parts, ignore_index=True)


def combined_rank(incumbent, additions, policy='protected'):
    if additions.empty:
        return rank(incumbent)
    ordered = scoring_order(pd.concat([incumbent.assign(new=False), additions.assign(new=True)], ignore_index=True))
    if policy == 'joint':
        return ordered_guesses(ordered)
    if policy != 'protected':
        raise ValueError(f'Unknown catalogue policy {policy}')
    # Preserve all incumbent pairwise orders. Only admit an additional molecule
    # above a baseline candidate when its own evidence exceeds that candidate's.
    ranked = scoring_order(incumbent).groupby('molecule_id', sort=False).inchikey14.agg(list)
    parts = []
    for mid, rows in ordered.groupby('molecule_id', sort=False):
        base = rows.loc[~rows.new].set_index('inchikey14', drop=False).loc[ranked.at[mid]].reset_index(drop=True)
        new = rows.loc[rows.new].head(6).copy()
        if not len(new):
            parts.append(base)
            continue
        # A measured match or a strongly documented top candidate provides
        # independent support. With weaker evidence the first two places stay open.
        protected = 2 if base.reference.iat[0] >= 1.2 or base.prior.iat[0] >= 1.5 else 0
        base['slot'] = np.arange(len(base), dtype=float)
        floor = np.minimum.accumulate(base.evidence.to_numpy())
        new['slot'] = np.maximum(protected, np.searchsorted(-floor, -new.evidence.to_numpy()+.35,
                                                             side='right')) - .5
        parts.append(pd.concat([base, new], ignore_index=True).sort_values('slot', kind='stable'))
    return ordered_guesses(pd.concat(parts, ignore_index=True))
