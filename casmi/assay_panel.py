"""Materialize the fixed identity-disjoint Enveda assay challenge."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .chemistry import TEST_ADDUCTS, metric_key_cached


def sample_assays(train,mapping,blocked):
    rng = np.random.default_rng(26112649)
    eligible = mapping.loc[~mapping.identity_group.isin(blocked)]
    wish = {}
    for source,n in [('enveda-np-examples',96),('enveda-180',48)]:
        pool = eligible.libs.str.contains(r'(?:^|;)'+source+r'(?:;|$)',regex=True)
        groups = np.sort(eligible.loc[pool,'identity_group'].unique())
        wish[source]=(rng.permutation(groups)[:n*3],n)
    wanted = {int(g) for order,_ in wish.values() for g in order}
    link = mapping.loc[mapping.identity_group.isin(wanted),['inchikey14','identity_group']].drop_duplicates()
    links = link.set_index('inchikey14').identity_group
    raw = pa.array(link.inchikey14.drop_duplicates().tolist())
    sources = pa.array(list(wish))
    columns = ['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
               'ms2_normalized_intensities','collision_energy_ev','instrument_type']
    parts = []
    for b in pq.ParquetFile(train).iter_batches(columns=columns,batch_size=8192,use_threads=False):
        mask = pc.and_(pc.is_in(b['inchikey14'],value_set=raw),pc.is_in(b['ingest_lib'],value_set=sources))
        part = b.filter(mask)
        if len(part):
            parts.append(part.to_pandas())
    rows = pd.concat(parts,ignore_index=True)
    rows['group']=rows.inchikey14.map(links)
    grouped=dict(tuple(rows.loc[rows.adduct.isin(TEST_ADDUCTS)].groupby(['ingest_lib','group'])))
    samples,labels,chosen=[],[],set()
    for source,(order,n) in wish.items():
        count = 0
        for group in order:
            part=grouped.get((source,group))
            if group in chosen or part is None or not part.adduct.isin(['[M+H]+','[M-H]-']).any():
                continue
            raw_rows=part.loc[part.inchikey14.eq(part.inchikey14.iat[0])]
            sub=raw_rows.iloc[np.linspace(0,len(raw_rows)-1,min(6,len(raw_rows)),dtype=int)].copy()
            truth=metric_key_cached(sub.normalized_smiles.iat[0])
            if not truth:
                continue
            mid=f'prospective_{len(labels):03d}'
            sub['molecule_id']=mid
            sub['spectrum_id']=[f'{mid}_{i}' for i in range(len(sub))]
            samples.append(sub[['molecule_id','spectrum_id',*columns[3:]]])
            labels.append((mid,truth,int(group),source))
            chosen.add(group)
            count+=1
            if count==n:
                break
        if count!=n:
            raise ValueError(f'Only {count} eligible groups for {source}')
    return pd.concat(samples,ignore_index=True),pd.DataFrame(labels,columns=['molecule_id','truth','group','source'])


def indexed_assays(train,mapping,probes):
    """Recover metadata for a published team validation panel by its original training row indices."""
    address = {int(sid.removeprefix('shadow_scan_')):(mid,sid,mass) for mid,sid,mass in probes}
    if len(address)!=len(probes):
        raise ValueError('Duplicate original spectrum indices')
    positions = np.array(sorted(address))
    columns = ['inchikey14','normalized_smiles','ingest_lib','adduct','precursor_mz','ms2_mzs',
               'ms2_normalized_intensities','collision_energy_ev','instrument_type']
    groups=mapping[['inchikey14','identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    observed, truth, offset = [], {}, 0
    for batch in pq.ParquetFile(train).iter_batches(columns=columns,batch_size=8192,use_threads=False):
        lo,hi = np.searchsorted(positions,[offset,offset+len(batch)])
        if lo<hi:
            subset=batch.take(positions[lo:hi]-offset).to_pandas()
            for idx,r in zip(positions[lo:hi],subset.itertuples(index=False)):
                mid,sid,mass=address[idx]
                if abs(r.precursor_mz-mass)>1e-8:
                    raise RuntimeError('The stored validation index refers to different measured spectra')
                target=(metric_key_cached(r.normalized_smiles),int(groups.at[r.inchikey14]),r.ingest_lib)
                if target!=truth.setdefault(mid,target):
                    raise ValueError('A query spans multiple reference identities')
                observed.append((mid,sid,*r[3:]))
        offset+=len(batch)
    if len(observed)!=len(probes):
        raise RuntimeError('Unable to recover all required spectra')
    return (pd.DataFrame(observed,columns=['molecule_id','spectrum_id',*columns[3:]]),
            pd.DataFrame.from_dict(truth,orient='index',columns=['truth','group','source']).rename_axis('molecule_id').reset_index())
