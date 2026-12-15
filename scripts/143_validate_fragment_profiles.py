"""Search independent instrument libraries using pooled and ordered fragment profiles."""
from collections import defaultdict
from functools import lru_cache
from importlib import import_module
from itertools import combinations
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
from casmi.energy_contrasts import choose_pairs, scalar_energy
from casmi.fragment_profiles import compare, profile, scan
from casmi.scoring_identity import connectivity, scored_rank

bench = import_module('125_validate_analogue_fusion')
DATA = ROOT / 'analog_research'
OUT = DATA / 'fragment_profiles'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
EXTERNAL = {'pluskal_ms2', 'riken', 'massbank', 'masaryk'}


def make_queries(frame):
    frame = frame.reset_index(drop=True)
    meta = frame[['molecule_id', 'instrument_type', 'adduct']].copy()
    meta['row'] = np.arange(len(frame))
    meta['num_peaks'] = frame.ms2_mzs.map(len)
    meta['ev'] = frame.collision_energy_ev.map(scalar_energy)
    selected, copies = [], set()
    for pair in choose_pairs(meta).itertuples():
        series = []
        for ix, energy in [(pair.low, pair.lo_ev), (pair.high, pair.hi_ev)]:
            r = frame.iloc[ix]
            item = scan(energy, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities)
            if item is not None:
                series.append(item)
                copies.add(item.signature)
        if len(series) == 2 and isinstance(pair.instrument_type, str):
            low, high = series
            mass = .5 * (low.precursor + high.precursor)
            tolerance = max(.003, mass * 12.e-6)
            if abs(low.precursor - high.precursor) <= 2 * tolerance:
                selected.append(dict(mid=pair.molecule_id, adduct=pair.adduct, mass=mass,
                                     tims='timstof' in pair.instrument_type.lower(), low=low.energy,
                                     high=high.energy, vector=profile(low, high)))
    return selected, copies


def mass_bounds(masses, measured):
    tolerance = np.maximum(.003, measured * 12.e-6)
    return (np.searchsorted(masses, measured-tolerance, side='left'),
            np.searchsorted(masses, measured+tolerance, side='right'))


def collect(queries, copies, train=TRAIN):
    masses = np.sort([q['mass'] for q in queries])
    sources = pa.array(sorted(EXTERNAL | {'enveda-180'}))
    columns = ['ingest_lib', 'instrument_type', 'adduct', 'inchikey14', 'normalized_smiles',
               'precursor_mz', 'num_peaks', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    bank, smiles = defaultdict(dict), {}
    removed = read = 0
    for batch in pq.ParquetFile(train).iter_batches(batch_size=8192, columns=columns, use_threads=False):
        measured = batch['precursor_mz'].to_numpy(zero_copy_only=False)
        lo, hi = mass_bounds(masses, measured)
        in_bank = pc.is_in(batch['ingest_lib'], value_set=sources).to_numpy(zero_copy_only=False)
        mask = (hi > lo) & np.isfinite(measured) & in_bank
        idx = np.flatnonzero(mask)
        for row in batch.take(idx).to_pylist():
            source, instrument = row['ingest_lib'], str(row['instrument_type']).lower()
            tims = 'timstof' in instrument
            if not instrument or instrument in ('none', 'unknown') or tims != (source == 'enveda-180'):
                continue
            energy = scalar_energy(row['collision_energy_ev'])
            if not np.isfinite(energy) or not row['inchikey14'] or not row['normalized_smiles']:
                continue
            key = (row['adduct'], tims, row['inchikey14'], source, instrument)
            sample = scan(energy, row['precursor_mz'], row['ms2_mzs'], row['ms2_normalized_intensities'])
            if sample is None:
                continue
            read += 1
            if sample.signature in copies:
                removed += 1
                continue
            prior = bank[key].get(energy)
            if prior is None or len(sample.mz) > len(prior.mz):
                bank[key][energy] = sample
                smiles[key] = row['normalized_smiles']
    return bank, smiles, dict(reference_scans=read, copied_scans_removed=removed)


def score_queries(queries, bank, smiles):
    by_mode = defaultdict(list)
    for q in queries:
        by_mode[q['adduct'], not q['tims']].append(q)
    scores = []
    for key, series in bank.items():
        adduct, tims, _, source, instrument = key
        options = [(a, b) for a, b in combinations(sorted(series), 2) if b-a >= 15.]
        if not options:
            continue
        precursors = [x.precursor for x in series.values()]
        if max(precursors) - min(precursors) > 2 * max(.003, np.median(precursors) * 12.e-6):
            continue
        @lru_cache(maxsize=16)
        def vector(a, b):
            return profile(series[a], series[b])
        mass = float(np.median(precursors))
        tolerance = max(.003, mass * 12.e-6)
        for query in by_mode[adduct, tims]:
            if abs(mass - query['mass']) > tolerance:
                continue
            a, b = min(options, key=lambda e: abs(e[0]-query['low']) + abs(e[1]-query['high']))
            if any(abs(series[e].precursor - query['mass']) > tolerance for e in (a, b)):
                continue
            pooled, ordered, reverse, shared = compare(*query['vector'], *vector(a, b))
            if shared >= 3 and pooled >= .15:
                scores.append((query['mid'], adduct, smiles[key], source, instrument,
                               pooled, ordered, reverse, shared, a, b))
    return pd.DataFrame(scores, columns=['molecule_id','adduct','smiles','source','instrument',
                                        'pooled','ordered','reverse','shared','ref_low','ref_high'])


def aggregate(g):
    # Each arm chooses its own best reference, so orientation has no selection advantage.
    ranks = {}
    for arm in ('pooled', 'ordered', 'reverse'):
        best = (g.sort_values([arm, 'smiles'], ascending=[False, True], kind='stable')
                .drop_duplicates(['identity','adduct']).copy())
        best['vote'] = best.groupby('identity', sort=False)[arm].transform('mean')
        best = (best.sort_values(['vote',arm,'smiles'], ascending=[False,False,True], kind='stable')
                .drop_duplicates('identity'))
        ranks[arm] = best
    return ranks


def insert(parent, smiles, where):
    identity = connectivity(smiles)
    keys = [connectivity(s) for s in parent]
    if identity in keys[:where+1]:
        return list(parent)
    remaining = [s for s, key in zip(parent, keys) if key != identity]
    remaining.insert(min(where, len(remaining)), smiles)
    return remaining[:25]


def validate(name, truth, anchors, strengths, evidence, paired_ids):
    by_id = {m: g for m, g in evidence.groupby('molecule_id', sort=False)}
    records = []
    for mid, answer in truth.items():
        parent = anchors[mid]
        original = scored_rank(parent, answer)
        rec = dict(molecule_id=mid, parent=original, has_pair=mid in paired_ids,
                   references=0, qualified=False, correct_reference=False, head=original, second=original)
        rec.update({arm:0 for arm in ('pooled','ordered','reverse')})
        if mid in by_id:
            rank = aggregate(by_id[mid])
            rec['references'] = len(rank['ordered'])
            for arm, rows in rank.items():
                rec[arm] = scored_rank(rows.smiles.iloc[:25], answer)
            rec['correct_reference'] = connectivity(answer) in set(rank['ordered'].identity)
            rows = rank['ordered']
            first = rows.iloc[0]
            margin = first.vote - (rows.vote.iat[1] if len(rows)>1 else 0.)
            rec['qualified'] = bool(first.pooled >= .65 and first.ordered >= .55 and first.shared >= 5
                                    and first.ordered-first.reverse >= .06 and margin >= .08
                                    and strengths.get(mid, 0.) < .825)
            if rec['qualified']:
                for arm, pos in [('head', 0), ('second', 1)]:
                    rec[arm] = scored_rank(insert(parent, first.smiles, pos), answer)
        records.append(rec)
    table = pd.DataFrame(records).set_index('molecule_id')
    table.to_parquet(OUT/(name+'_ranks.parquet'))
    report = dict(molecules=len(table), paired=int(table.has_pair.sum()), compared=int(table.references.gt(0).sum()),
                  known_reference=int(table.correct_reference.sum()), qualified=int(table.qualified.sum()),
                  ordered_vs_pooled=bench.paired(table.pooled,table.ordered),
                  ordered_vs_reversed=bench.paired(table.reverse,table.ordered),
                  head=bench.paired(table.parent,table['head']), second=bench.paired(table.parent,table.second))
    subset = table.loc[table.correct_reference & table.references.gt(1)]
    if len(subset):
        report['competing_known_references'] = bench.paired(subset.pooled, subset.ordered)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [bench.retrieval.panels(native)[0] for native in (False, True)]
    queries, copies = make_queries(pd.concat(frames, ignore_index=True))
    bank, smiles, stats = collect(queries, copies)
    evidence = score_queries(queries, bank, smiles)
    evidence['identity'] = evidence.smiles.map({s:connectivity(s) for s in evidence.smiles.unique()})
    evidence = evidence.dropna(subset=['identity'])
    evidence.to_parquet(OUT/'independent_reference_evidence.parquet', index=False)
    paired_ids = {q['mid'] for q in queries}
    report = dict(search=dict(stats, query_pairs=len(queries), reference_groups=len(bank), hits=len(evidence)))
    for native in (False, True):
        for name, truth, anchors, strengths in bench.sources(native):
            result = validate(name, truth, anchors, strengths, evidence, paired_ids)
            report[name] = result
            print(name, result['compared'], result['known_reference'], result['qualified'],
                  round(result['head']['delta'], 5), round(result['second']['delta'], 5), flush=True)
    (OUT/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
