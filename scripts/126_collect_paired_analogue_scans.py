"""Recover the measured reference spectrum for the strongest single-edit analogue matches."""
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fingerprint_agreement import ADDUCT_ORDER

retrieval = import_module('122_validate_conjugate_retrieval')
OUT = ROOT / 'analog_research/paired_analogue_scans'
COLS = ['molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ac, _ = retrieval.public_modules()
    scans, requests = [], []
    for native, directory in [(False, 'conjugate_retrieval'), (True, 'conjugate_retrieval_native')]:
        query, _ = retrieval.panels(native)
        scans.append(query[COLS].copy())
        path = retrieval.DATA / directory
        hits = pd.read_parquet(path / 'hits.parquet')
        # One independent measured query/reference pair per structure; at most three structures per query.
        best = (hits.loc[hits.cosine.ge(.60)].sort_values('cosine', ascending=False, kind='stable')
                .drop_duplicates(['molecule_id', 'key']).groupby('molecule_id', sort=False).head(3))
        requests.append(best)
    query = pd.concat(scans, ignore_index=True).set_index(['molecule_id', 'spectrum_id'])
    if not query.index.is_unique:
        raise ValueError('Repeated measured acquisition identifiers')
    wanted = defaultdict(dict)
    used = []
    pair_id = 0
    for hit in pd.concat(requests, ignore_index=True).itertuples(index=False):
        q = query.loc[(hit.molecule_id, hit.scan)]
        if q.adduct not in ADDUCT_ORDER:
            continue
        mz, intensity = ac.top_peaks(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz)
        wanted[hit.key, q.adduct][pair_id] = (q.precursor_mz - hit.delta, q.precursor_mz, mz, intensity, hit.cosine)
        used.append(dict(pair_id=pair_id, molecule_id=hit.molecule_id, query_id=hit.scan, reference_key=hit.key,
                         reference_smiles=hit.smiles, cosine=hit.cosine, delta=hit.delta, adduct=q.adduct))
        pair_id += 1
    matches, reference_spectra = {}, {}
    wanted_keys = pa.array(sorted({k for k, _ in wanted}))
    fields = ['ingest_lib', 'inchikey14', *COLS[2:]]
    offset = 0
    for part in pq.ParquetFile(retrieval.TRAIN).iter_batches(batch_size=16384, columns=fields):
        mask = pc.and_(pc.not_equal(part['ingest_lib'], 'enveda-180'),
                       pc.is_in(part['inchikey14'], value_set=wanted_keys))
        indices = pc.indices_nonzero(mask)
        for rawpos, reference in zip(indices.to_pylist(), part.take(indices).to_pylist()):
            group = wanted.get((reference['inchikey14'], reference['adduct']))
            if not group:
                continue
            lm, li = None, None
            for pair, (theory, qp, qm, qi, expected) in list(group.items()):
                # The original search imposed a measured reference tolerance after checking theoretical mass.
                rp = reference['precursor_mz']
                if abs(theory - rp) > .025:
                    continue
                if lm is None:
                    lm, li = ac.top_peaks(reference['ms2_mzs'], reference['ms2_normalized_intensities'], rp)
                cos, n = ac.modcos(qm, qi, lm, li, qp - rp, ac.FRAG_TOL)
                if n >= ac.MIN_MATCH and abs(cos - expected) <= 1.e-7:
                    index = offset + rawpos
                    rid = 'ref_' + str(index)
                    matches[pair] = rid
                    reference_spectra[rid] = dict(molecule_id=rid, spectrum_id=rid, **{c: reference[c] for c in COLS[2:]})
                    del group[pair]
        offset += len(part)
    pairs = pd.DataFrame(used)
    pairs['reference_id'] = pairs.pair_id.map(matches)
    if pairs.reference_id.isna().any():
        raise ValueError(f'Exact measured reference was not recovered for {pairs.reference_id.isna().sum()} pairs')
    refs = pd.DataFrame(reference_spectra.values())
    q_used = query.loc[pd.MultiIndex.from_frame(pairs[['molecule_id', 'query_id']].drop_duplicates())].reset_index()
    q_used['original_molecule_id'] = q_used.molecule_id
    q_used['molecule_id'] = q_used['molecule_id'].astype(str) + '|' + q_used.spectrum_id.astype(str)
    pairs['query_spectrum_id'] = pairs.molecule_id.astype(str) + '|' + pairs.query_id.astype(str)
    for table in (q_used, refs):
        table['spectrum_id'] = table.spectrum_id.astype(str)
        for column in ('collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'):
            table[column] = [np.asarray(x, dtype=float).reshape(-1).tolist() for x in table[column]]
    pairs['query_id'] = pairs.query_id.astype(str)
    q_used.to_parquet(OUT / 'queries.parquet', index=False)
    refs.to_parquet(OUT / 'references.parquet', index=False)
    pairs.to_parquet(OUT / 'pairs.parquet', index=False)
    report = dict(pairs=len(pairs), molecules=pairs.molecule_id.nunique(), query_scans=len(q_used),
                  reference_scans=len(refs), source_rows_read=offset,
                  reference_minimum_cosine=float(pairs.cosine.min()))
    (OUT / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(report, flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
