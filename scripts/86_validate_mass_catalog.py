"""Replay mass-catalogue retrieval against the original 0.509 candidate lists."""
import argparse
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
from casmi.compact_spectral import score_model as compact_score
from casmi.forward_spectrum import score_model as ridge_score
from casmi.mass_catalog import MODEL_WEIGHTS, append_proposals, candidates_by_mass, ordered_matches, score_matches
from casmi.scoring_identity import composition, connectivity, scored_rank

replay = import_module('68_validate_isomer_ranker')
research = ROOT / 'analog_research'
archive = research / 'archive_replay/scored'


def load_catalog(extra):
    official = pd.read_parquet(replay.bench.CATALOG, columns=['smiles', 'mono_mass'])
    lotus = pd.read_parquet(ROOT / 'tools/_lotus/candidates_lotus.parquet',
                           columns=['smiles', 'monoisotopic_mass'])
    sources = [official.rename(columns={'mono_mass': 'mass'}).assign(catalog='official'),
               lotus.rename(columns={'monoisotopic_mass': 'mass'}).assign(catalog='lotus')]
    if extra:
        sources.append(pd.read_parquet(extra, columns=['smiles', 'mass']).assign(catalog='coconut'))
    return pd.concat(sources, ignore_index=True).dropna(subset=['smiles', 'mass'])


def panels():
    q = pd.read_parquet(archive / 'effective_query_spectra.parquet')
    anchor = pd.read_csv(archive / 'shadow_anchor.csv', dtype=str).set_index('molecule_id').smiles
    yield 'archive', archive, q, anchor.str.split(';').to_dict()
    for name in replay.PANELS:
        yield name, *replay.read_panel(name)


def identity(s):
    return composition(s), connectivity(s)


def measure(anchor, baseline, proposals, truth):
    changes = {mid for mid in proposals if proposals[mid] != anchor[mid]}
    ranks = baseline.copy()
    for mid in changes:
        ranks.at[mid] = scored_rank(proposals[mid], truth[mid])
    report = replay.bench.validation.summarize(baseline, ranks, baseline.index.isin(changes))
    report['genuine_misses_recovered'] = int((baseline.eq(0) & ranks.gt(0)).sum())
    report['correct_answers_dropped'] = int((baseline.gt(0) & ranks.eq(0)).sum())
    return ranks, report


def confirmed_second(anchor, proposals, scores, channel):
    placements = dict(proposals)
    columns = [f'{name}_{channel}' for name in MODEL_WEIGHTS]
    confirmed = set()
    for mid, values in proposals.items():
        base = anchor[mid]
        if base == values or len(base) < 2:
            continue
        comparison = [(mid, values[-1]), (mid, base[1])]
        pair = scores[columns].reindex(comparison).to_numpy()
        margins = pair[0] - pair[1]
        if not (np.all(margins > 0) and np.count_nonzero(margins >= .08) >= 2):
            continue
        placements[mid] = base[:1] + [values[-1]] + base[1:24]
        confirmed.add(mid)
    return placements, confirmed


def measure_catalog(anchor, baseline, scores, candidates, truth, catalogs, out, name, mask=None):
    report = {}
    if mask is not None:
        candidates = candidates.loc[mask]
    for channel in ('analogue', 'control'):
        sorted_rows = ordered_matches(scores, candidates, catalogs, channel=channel)
        # Remove the correct guesses only for a separate recovery stress test.
        stripped = {mid: [s for s in guesses if identity(s) != identity(truth[mid])]
                    for mid, guesses in anchor.items()}
        masked = append_proposals(stripped, sorted_rows, slots=3)
        masked_ranks = pd.Series({mid: scored_rank(guesses, truth[mid]) for mid, guesses in masked.items()})
        report[channel] = {'recovers_deliberately_removed': int(masked_ranks.gt(0).sum())}
        proposals = append_proposals(anchor, sorted_rows)
        arms = dict(last=proposals, last_three=append_proposals(anchor, sorted_rows, slots=3))
        arms['confirmed_second'], confirmed = confirmed_second(anchor, proposals, scores, channel)
        for arm, guesses in arms.items():
            ranks, details = measure(anchor, baseline, guesses, truth)
            details['changed_to_second'] = len(confirmed) if arm == 'confirmed_second' else 0
            details['recovered_rank'] = ranks.loc[baseline.eq(0) & ranks.gt(0)].to_dict()
            report[channel][arm] = details
            if arm == 'confirmed_second':
                pd.DataFrame(dict(anchor=baseline, new=ranks, moved_second=baseline.index.isin(confirmed))).to_csv(
                    out / f'{name}_{channel}_rank_changes.csv')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=['archive', *replay.PANELS], action='append')
    parser.add_argument('--coconut', type=Path, help='Add a fixed external COCONUT structure table')
    parser.add_argument('--reuse-scores', type=Path, help='Reuse spectral features from the same query and catalogue in one panel')
    parser.add_argument('--out', type=Path, default=research / 'mass_catalog')
    args = parser.parse_args()
    if args.reuse_scores and len(args.panel or []) != 1:
        parser.error('--reuse-scores requires exactly one --panel')
    if args.reuse_scores and args.coconut:
        parser.error('Score the expanded catalogue with the new structure source')
    args.out.mkdir(exist_ok=True, parents=True)
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    catalog = load_catalog(args.coconut)
    sources = tuple(catalog.catalog.unique())
    models = [('ridge', ridge_score, research / 'forward480')]
    models += [(kind, compact_score, research / 'compact_models' / f'compact_{kind}.npz')
               for kind in ('forward', 'direct')]
    for name, folder, query, anchor in panels():
        if args.panel and name not in args.panel:
            continue
        truth = replay.indexed.resolve_smiles(replay.bench.TRAIN, query)
        baseline = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
        computed = pd.Series({m: scored_rank(anchor[m], truth[m]) for m in anchor})
        if not baseline.eq(computed).all():
            raise ValueError(f'Original pipeline ranks changed on {name}')
        candidates = candidates_by_mass(query, catalog)
        print(name, len(candidates), 'mass-matched candidates', flush=True)
        if args.reuse_scores:
            scores = pd.read_parquet(args.reuse_scores)
            if not scores.index.is_unique or not set(scores.index.get_level_values('molecule_id')) <= set(anchor):
                raise ValueError('Reused model scores must belong to the selected panel')
        else:
            with threadpool_limits(limits=2, user_api='blas'):
                scores = score_matches(anchor, candidates, query, models, with_control=True)
            scores.to_parquet(args.out / f'{name}_model_scores.parquet')
        print(name, len(scores), 'candidates with all spectral scores', flush=True)
        blocked = {identity(s) for s in truth.values()}
        relevant_compositions = {elements for elements, _ in blocked}
        candidate_compositions = candidates.smiles.map(composition)
        relevant = candidate_compositions.isin(relevant_compositions)
        candidates['identity'] = pd.Series(None, index=candidates.index, dtype=object)
        candidates.loc[relevant, 'identity'] = candidates.loc[relevant, 'smiles'].map(identity)
        eligible = ~candidates.catalog.eq('official') | ~candidates.identity.isin(blocked)
        report = {'catalog_size': catalog.groupby('catalog').size().to_dict(),
                  'eligible_queries': scores.index.get_level_values('molecule_id').nunique(),
                  'catalogue_presence': {source: int(sum(identity(truth[mid]) in set(rows.identity)
                       for mid, rows in candidates.loc[candidates.catalog.eq(source)].groupby('molecule_id')))
                                         for source in catalog.catalog.unique()}}
        variants = [('full', sources, None), ('lotus', ('lotus',), None),
                    ('train_identity_purged', sources, eligible)]
        if args.coconut:
            variants.append(('coconut', ('coconut',), None))
        for version, catalogs, allow in variants:
            report[version] = measure_catalog(anchor, baseline, scores, candidates, truth, catalogs,
                                              args.out, f'{name}_{version}', mask=allow)
        candidates.drop(columns='identity').to_parquet(args.out / f'{name}_candidates.parquet', index=False)
        (args.out / f'{name}_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        for version, _, _ in variants:
            deltas = {channel: {method: good['delta'] for method, good in perf.items() if isinstance(good, dict)}
                      for channel, perf in report[version].items()}
            print(name, version, deltas, flush=True)


if __name__ == '__main__':
    main()
