"""Measure the retrieval ceiling and paired rank changes from additional structure records."""
import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.broad_catalogue import additional_features, combined_rank, source_candidates
from casmi.catalogue_evidence import raw_key
from casmi.compact_spectral import score_model as compact
from casmi.forward_spectrum import score_model as forward
from casmi.scoring_identity import connectivity, scored_rank

catalog = import_module('86_validate_mass_catalog')
research = ROOT/'analog_research'


def source_report(candidates, truth):
    aliases = pd.read_parquet(catalog.replay.bench.CATALOG, columns=['scorer_key', 'inchikey14'])
    allowed = set(truth.answer.map(connectivity))
    aliases = aliases.loc[aliases.scorer_key.isin(allowed)].groupby('scorer_key').inchikey14.agg(set)
    accepted = {mid: aliases.get(connectivity(s), set()) | {raw_key(s), connectivity(s)}
                for mid, s in truth.answer.items()}
    mask = [key in accepted[mid] for mid, key in zip(candidates.molecule_id, candidates.inchikey14)]
    found = truth.index.isin(candidates.loc[mask, 'molecule_id'])
    report = {}
    for panel, frame in truth.assign(found=found).groupby('panel'):
        report[panel] = dict(targets=len(frame), present=int(frame.found.sum()),
                             present_among_original_misses=int((frame['rank'].eq(0) & frame.found).sum()))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--chembl-only', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    source = research/'catalogue_engine_replay'
    out = research/('broad_chembl_replay' if args.chembl_only else 'broad_catalogue_replay')
    out.mkdir(exist_ok=True)
    query = pd.concat([q.assign(molecule_id=name+'/'+q.molecule_id) for name, _, q, _ in catalog.panels()],
                      ignore_index=True)
    truth = pd.read_parquet(source/'confirmed.parquet')
    assert set(query.molecule_id) == set(truth.index)
    incumbent = pd.read_parquet(source/'catalogue_features.parquet')
    chembl = research/'chembl_reference/chembl_candidates.parquet'
    pubchem = None if args.chembl_only else research/'broad_pubchem'
    paths = [chembl, source/'catalogue_features.parquet', ROOT/'casmi/broad_catalogue.py',
             ROOT/'casmi/catalogue_evidence.py', *([] if pubchem is None else
                                                    [pubchem/'tier2_meta.pkl', pubchem/'tier2_mass.npy'])]
    pins = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    for p in (source/'compact_direct.npz', source/'compact_forward.npz', *sorted((research/'forward480').glob('*.npz'))):
        pins[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    stamp = out/'inputs.json'
    cached = stamp.exists() and json.loads(stamp.read_bytes()) == pins
    if cached and (out/'broad_features.parquet').exists():
        new = pd.read_parquet(out/'broad_features.parquet')
    else:
        candidates = source_candidates(query, chembl, pubchem)
        ceiling = source_report(candidates, truth)
        print('Mass-compatible structures', len(candidates), 'retrieval ceiling', ceiling, flush=True)
        (out/'coverage.json').write_text(json.dumps(ceiling, indent=2)+'\n', encoding='utf8')
        models = [('forward', compact, source/'compact_forward.npz'),
                  ('direct', compact, source/'compact_direct.npz'), ('ridge', forward, research/'forward480')]
        counts = pd.read_parquet(research/'pubchemlite_reference/pubchemlite_popularity.parquet').set_index('key')
        literature = (.21*np.log1p(counts.pubmed_count.clip(0,3000))+.03*np.log1p(counts.patent_count.clip(0,1000))
                      +.09*np.log1p(counts.anno_type_count.clip(0,11)))
        new = additional_features(query, candidates, incumbent, models, literature)
        new.to_parquet(out/'broad_features.parquet', index=False)
        stamp.write_text(json.dumps(pins, indent=2)+'\n', encoding='utf8')
        print('New structures after prescreen', source_report(new, truth), flush=True)
    report = {}
    for policy in ('protected', 'joint'):
        guesses = combined_rank(incumbent, new, policy)
        ranks = pd.Series({mid: scored_rank(guesses[mid], s) for mid, s in truth.answer.items()})
        report[policy] = {}
        for (panel, origin), frame in pd.concat([truth.assign(stratum='all'),truth.assign(stratum=truth.source)]).groupby(['panel','stratum']):
            before, after = frame['rank'], ranks.loc[frame.index]
            result = catalog.replay.bench.validation.summarize(before, after, before.ne(after))
            result['recovered'] = int((before.eq(0) & after.gt(0)).sum())
            result['dropped'] = int((before.gt(0) & after.eq(0)).sum())
            report[policy][f'{panel}/{origin}'] = result
            if origin == 'all':
                print(policy, panel, 'MRR delta', round(result['delta'], 6),
                      'recovered/dropped', result['recovered'], result['dropped'], flush=True)
        pd.DataFrame(dict(baseline=truth['rank'], new=ranks)).to_parquet(out/f'{policy}_ranks.parquet')
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
