"""Select representative analogue scans across measured collision energies."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .analogue_neighborhood import HELD_SOURCES


def median_energy(values):
    if values is None:
        return np.nan
    levels = np.asarray(values,dtype=float).reshape(-1)
    levels = levels[np.isfinite(levels) & (levels > 0) & (levels <= 200)]
    return float(np.median(levels)) if len(levels) else np.nan


def reference_scans(train, mapping, blocked, adducts, include_screen=False):
    link = mapping[['inchikey14','identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    if not link.index.is_unique:
        raise ValueError('Multiple identity assignments for a reference key')
    excluded_sources = ['enveda-np-examples'] if include_screen else HELD_SOURCES
    eligible_adducts = pa.array(sorted(set(adducts)))
    sources = pa.array(excluded_sources)
    fields = ['inchikey14','ingest_lib','num_peaks','adduct','precursor_mz','collision_energy_ev']
    selected = []
    start = 0
    for batch in pq.ParquetFile(train).iter_batches(columns=fields,batch_size=32768,use_threads=False):
        allowed = pc.and_(pc.is_in(batch['adduct'],value_set=eligible_adducts),
                          pc.invert(pc.is_in(batch['ingest_lib'],value_set=sources)))
        allowed = pc.and_(allowed, pc.greater_equal(batch['num_peaks'], 4))
        table = batch.filter(allowed).to_pandas(strings_to_categorical=True)
        table.index = start + pc.indices_nonzero(allowed).to_numpy()
        start += len(batch)
        if table.empty:
            continue
        table['identity_group'] = table.inchikey14.astype(object).map(link)
        table = table.loc[~table.identity_group.isin(blocked) & table.identity_group.notna()
                          & table.precursor_mz.between(20,2000)].copy()
        table['identity_group'] = table.identity_group.astype('int64')
        table['energy'] = table.pop('collision_energy_ev').map(median_energy)
        table['energy_stratum'] = np.digitize(table.energy.fillna(0),[1,22,42,62])
        table['quality'] = -(table.num_peaks - 54).abs()
        representatives = table.groupby(['identity_group','adduct','energy_stratum'],observed=True).quality.idxmax()
        selected.append(table.loc[representatives,['identity_group','adduct','energy','energy_stratum','quality']])
    frame = pd.concat(selected)
    rows = frame.groupby(['identity_group','adduct','energy_stratum'],observed=True).quality.idxmax()
    return frame.loc[np.sort(rows.to_numpy())]
