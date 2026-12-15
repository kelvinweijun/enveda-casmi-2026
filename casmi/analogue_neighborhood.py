"""Rank isomers by the structures of mass-shifted, spectrally similar reference molecules."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse


HELD_SOURCES = ('enveda-np-examples', 'enveda-180')
BIN_WIDTH = 0.05
MASS_LIMIT = 1300.0
BLOCK = int(MASS_LIMIT / BIN_WIDTH) + 2
DIM = BLOCK * 4
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def spectrum_bins(mz, intensity, precursor):
    """Two offset binnings for each of product mass and precursor-relative loss."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(intensity, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 12) & (mz < precursor - 1.5)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return [], []
    keep = np.flatnonzero(it >= .005 * it.max())
    if len(keep) > 64:
        keep = keep[np.argpartition(it[keep], -64)[-64:]]
    if len(keep) < 3:
        return [], []
    mz, amp = mz[keep], np.sqrt(it[keep])
    cols, values = [], []
    for channel, mass in enumerate((mz, precursor - mz)):
        valid = (mass > 0) & (mass < MASS_LIMIT)
        x = mass[valid] / BIN_WIDTH
        for shifted in (0, 1):
            cols.append((channel * 2 + shifted) * BLOCK + (x + 0.5 * shifted).astype(np.int32))
            values.append(amp[valid])
    return np.concatenate(cols), np.concatenate(values).astype(np.float32)


def encode_spectra(rows):
    indices, values, ptr = [], [], [0]
    for mz, it, precursor in rows:
        col, val = spectrum_bins(mz, it, precursor)
        indices.extend(col)
        values.extend(val)
        ptr.append(len(values))
    result = sparse.csr_matrix((np.asarray(values, np.float32), np.asarray(indices, np.int32),
                                np.asarray(ptr, np.int32)), shape=(len(ptr) - 1, DIM))
    result.sum_duplicates()
    return result


def reference_rows(train, mapping, excluded, adducts, include_screen=False, *, source_names=None):
    cols = ['inchikey14', 'ingest_lib', 'adduct', 'precursor_mz', 'num_peaks']
    table = pq.read_table(train, columns=cols).to_pandas(strings_to_categorical=True)
    held = ('enveda-np-examples',) if include_screen else HELD_SOURCES
    table = table.loc[~table.ingest_lib.isin(held) & table.adduct.isin(adducts)
                      & table.num_peaks.ge(4) & table.precursor_mz.between(20, 2000)].copy()
    if source_names is not None:
        table = table.loc[table.ingest_lib.isin(source_names)]
    links = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    if not links.index.is_unique:
        raise ValueError('Ambiguous raw identity links')
    table['identity_group'] = table.inchikey14.astype(object).map(links)
    table = table.dropna(subset=['identity_group'])
    table['identity_group'] = table.identity_group.astype('int64')
    table = table.loc[~table.identity_group.isin(excluded)].copy()
    # Choose a single representative per identity/adduct across libraries, using labels from neither panel.
    table['quality'] = table.num_peaks.clip(upper=64) - .015 * (table.num_peaks - 64).abs()
    idx = table.groupby(['identity_group', 'adduct'], observed=True).quality.idxmax()
    return table.loc[np.sort(idx.to_numpy()), cols + ['identity_group']]


def index_spectra(train, selected, *, encoder=encode_spectra):
    file = pq.ParquetFile(train)
    start, chunks = 0, []
    positions = selected.index.to_numpy()
    spectra_columns = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']
    for batch in file.iter_batches(batch_size=8192, columns=spectra_columns, use_threads=False):
        lo, hi = np.searchsorted(positions, [start, start + len(batch)])
        if hi > lo:
            part = batch.take(positions[lo:hi] - start).to_pandas()
            chunks.append(encoder(part.itertuples(index=False, name=None)))
        start += len(batch)
    if not chunks:
        raise ValueError('No eligible reference spectra')
    bank = sparse.vstack(chunks, format='csr')
    if bank.shape[0] != len(positions):
        raise ValueError('Reference scan index lost alignment')
    return bank


def normalize(matrix, idf):
    scaled = matrix.tocsr(copy=True)
    for start in range(0,scaled.shape[0],4096):
        stop = min(start + 4096,scaled.shape[0])
        lo,hi = scaled.indptr[[start,stop]]
        row_sizes = np.diff(scaled.indptr[start:stop+1])
        values = scaled.data[lo:hi]
        values *= idf[scaled.indices[lo:hi]]
        row_ids = np.repeat(np.arange(stop-start),row_sizes)
        norms = np.sqrt(np.bincount(row_ids,weights=values*values,minlength=stop-start))
        values *= np.repeat(1./np.maximum(norms,1e-10),row_sizes)
    return scaled


def search(train, mapping, query, excluded=(), include_screen=False):
    """Only the partition builder can supply excluded alias groups. No query labels enter scoring."""
    query = query.reset_index(drop=True)
    selected = reference_rows(train, mapping, excluded, set(query.adduct),include_screen)
    print(f'Selected {len(selected)} scans of {selected.identity_group.nunique()} external molecules', flush=True)
    bank = index_spectra(train, selected)
    df = np.bincount(bank.indices, minlength=DIM)
    idf = np.sqrt(np.clip(np.log((len(selected) + 1) / (df + 1)), 1., 8.)).astype(np.float32)
    bank = normalize(bank, idf)
    qvec = normalize(encode_spectra(query[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                                    .itertuples(index=False, name=None)), idf)
    refs = selected.reset_index(drop=True)
    # One randomized identity per reference, matched on source, adduct and a 10-Da precursor window.
    # This provides a control for neighbourhood density while retaining the real spectral match weights.
    controls = np.full(len(refs), -1, dtype=np.int64)
    rng = np.random.default_rng(261126)
    for ix in refs.groupby([refs.ingest_lib, refs.adduct, (refs.precursor_mz / 10).astype(int)],
                           observed=True).indices.values():
        if len(ix) > 1:
            perm = rng.permutation(ix)
            controls[perm] = np.roll(perm, 1)
    records = []
    for adduct, qix in query.groupby('adduct', sort=False).indices.items():
        rix = np.flatnonzero(refs.adduct.eq(adduct).to_numpy())
        if not len(rix):
            continue
        bank_adduct = bank[rix]
        rmass = refs.precursor_mz.to_numpy()[rix]
        for offset in range(0, len(qix), 12):
            qbatch = qix[offset:offset + 12]
            similarity = (qvec[qbatch] @ bank_adduct.T).toarray()
            for qi, sims in zip(qbatch, similarity):
                q = query.iloc[qi]
                delta = np.abs(rmass - q.precursor_mz)
                # Different neutral masses with consistent precursor adduct. Excludes exact matches even at inference.
                eligible = np.flatnonzero((delta > 2.5) & (delta < 205.) & (sims >= .16))
                if len(eligible) > 32:
                    eligible = eligible[np.argpartition(sims[eligible], -32)[-32:]]
                for pos in eligible:
                    rid = rix[pos]
                    control = controls[rid]
                    records.append((q.molecule_id, q.spectrum_id, int(refs.identity_group.iat[rid]),
                                    float(sims[pos]), int(refs.identity_group.iat[control]) if control >= 0 else -1))
    hits = pd.DataFrame(records, columns=['molecule_id', 'spectrum_id', 'reference', 'similarity', 'control'])
    stats = dict(scans=len(selected), reference_identities=int(selected.identity_group.nunique()),
                 spectra=len(query), hits=len(hits), blocked_groups=len(set(excluded)),
                 excluded_sources=['enveda-np-examples'] if include_screen else list(HELD_SOURCES))
    return hits, stats


@lru_cache(maxsize=50000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return (FINGERPRINT.GetFingerprint(mol), rdMolDescriptors.CalcMolFormula(mol)) if mol else (None, '')


def features(candidates, hits, mapping):
    canonical = mapping.drop_duplicates('identity_group').set_index('identity_group').smiles.to_dict()
    by_query = dict(tuple(hits.groupby('molecule_id'))) if len(hits) else {}
    result = []
    for mid, smiles in candidates.items():
        frame = by_query.get(mid)
        refs = []
        if frame is not None:
            # A reference contributes once even when several intensities, energies, or adducts rediscover it.
            grouped = frame.sort_values('similarity', ascending=False).drop_duplicates('reference').head(16)
            for r in grouped.itertuples(index=False):
                real = structure(canonical[r.reference])[0]
                control = structure(canonical[r.control])[0] if r.control >= 0 else None
                if real is not None and control is not None:
                    refs.append((r.similarity, real, control))
        w = np.asarray([t[0] for t in refs])
        for rank, s in enumerate(smiles, 1):
            fp, formula = structure(s)
            scores = [0., 0.]
            if fp is not None and len(w):
                for j in (1, 2):
                    chem = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, [t[j] for t in refs]))
                    # A candidate needs both discriminative molecular environments and matching fragmentation.
                    score = w * np.maximum(chem - .12, 0.)
                    scores[j - 1] = float(.65 * score.max() + .35 * np.sort(score)[-3:].mean())
            result.append((mid, rank, s, formula, len(w) >= 2, len(w), float(w.max()) if len(w) else 0., *scores))
    return pd.DataFrame(result, columns=['molecule_id', 'rank', 'smiles', 'formula', 'eligible', 'neighbors',
                                         'spectral_max', 'analogue', 'control'])


def reorder(rows, column, margin, lock=0):
    """One promotion within the incumbent formula. Each rank crossed must pay the fixed evidence margin."""
    rows = rows.sort_values('rank')
    order = rows['rank'].to_list()
    if len(rows) <= lock or not rows.formula.iat[lock] or not rows.eligible.iat[lock]:
        return order
    head = rows.iloc[lock]
    options = rows.iloc[lock + 1:8]
    options = options.loc[options.formula.eq(head.formula)]
    if options.empty:
        return order
    utility = options[column] - head[column] - margin * np.log2(options['rank'] - lock)
    winner = utility.idxmax()
    if utility.loc[winner] > 0:
        rank = int(options.loc[winner, 'rank'])
        order.remove(rank)
        order.insert(lock, rank)
    return order
