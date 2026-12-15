"""Test whether independent spectral models corroborate deep-candidate promotions."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.deep_ranking import deep_features
from casmi.energy_spectrum import score_model as forward_scores
from casmi.forward_spectrum import score_model as ridge_scores
from casmi.isomer_matcher import score_model as direct_scores
from casmi.scoring_identity import scored_rank
from casmi.shortlist_ranking import FEATURES, PROMOTION_THRESHOLD, propose_promotions
from casmi.spectral_confirmation import apply_positions, approved, score_agreement

evaluation = import_module('82_validate_deep_shortlist')
calibration, replay = evaluation.calibration, evaluation.replay
RESEARCH = ROOT / 'analog_research'


def candidate_frame(folder, fitted, locked, all_candidates):
    anchor = evaluation.lists(folder / 'shadow_anchor.csv')
    prior = folder / 'submission_before_vt.csv'
    if not prior.is_file():
        prior = folder / 'layers/submission_before_vt.csv'
    rows = deep_features(anchor, evaluation.lists(prior), pd.read_parquet(folder / 'frozen_candidate_evidence.parquet'), anchor)
    evaluated = rows if all_candidates else rows.loc[rows.corroborated]
    if fitted is None:
        candidates = propose_promotions(evaluated, locked)
    else:
        candidates = calibration.predict(fitted, evaluated, FEATURES).reset_index()
        candidates = candidates.loc[candidates.probability.ge(PROMOTION_THRESHOLD)]
    return anchor, candidates[['molecule_id', 'rank', 'probability']].merge(
        evaluated[['molecule_id', 'rank', 'corroborated']], on=['molecule_id', 'rank'], validate='one_to_one')


def measure(folder, anchor, deep, models, all_candidates):
    queries = pd.read_parquet(folder / 'effective_query_spectra.parquet')
    baseline = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
    all_molecules = set(deep.molecule_id)
    truth = replay.indexed.resolve_smiles(replay.bench.TRAIN, queries.loc[queries.molecule_id.isin(all_molecules)])
    gaps = score_agreement(anchor, deep, queries, models, with_control=True)
    arms = {'rank_two': (all_molecules, set())}
    for arm, channel in [('spectral_confirmation', 'analogue'), ('wrong_spectrum', 'control')]:
        candidates, heads = approved(deep, gaps, channel=channel, allow_uncorroborated=all_candidates)
        arms[arm] = (candidates, heads)
        if all_candidates:
            arms[f'{arm}_rank_two'] = (candidates, set())
    report = {}
    for policy, (changed, changed_head) in arms.items():
        order = apply_positions(anchor, deep, changed, changed_head)
        ranks = baseline.copy()
        for mid in changed:
            ranks[mid] = scored_rank(order[mid], truth[mid])
        report[policy] = replay.bench.validation.summarize(baseline, ranks, baseline.index.isin(changed))
        report[policy]['head_changes'] = len(changed_head)
    return gaps, report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--compact-dir', type=Path, help='Evaluate the quantized scorers in place of the original models')
    cli.add_argument('--all-candidates', action='store_true', help='Include candidates with weaker earlier-stage agreement')
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    models = [('ridge', ridge_scores, RESEARCH / 'forward480')]
    if args.compact_dir:
        from casmi.compact_spectral import score_model as compact_scores
        models += [(kind, compact_scores, args.compact_dir / f'compact_{kind}.npz') for kind in ('forward', 'direct')]
    else:
        models += [('forward', forward_scores, RESEARCH / 'isomer_model/energy_forward.pt'),
                   ('direct', direct_scores, RESEARCH / 'direct_isomer/isomer_matcher.pt')]
    weights = json.loads((calibration.WORK / 'scoring_policy.json').read_text())
    folds = {key: calibration.panel(key, folder)[0] for key, folder in replay.PANELS.items()}
    datasets = [('archive', evaluation.ARCHIVE, None)]
    for fit, val in [('development', 'independent'), ('independent', 'development')]:
        fitted, _ = calibration.fit(folds[fit], FEATURES)
        datasets.append((val, ROOT / 'anchor_control_results' / replay.PANELS[val], fitted))
    report = {}
    suffix = 'compact_spectral_agreement' if args.compact_dir else 'deep_spectral_agreement'
    if args.all_candidates:
        suffix += '_all'
    with threadpool_limits(limits=2, user_api='blas'):
        for name, folder, fitted in datasets:
            anchor, candidates = candidate_frame(folder, fitted, weights, args.all_candidates)
            if candidates.empty:
                continue
            features, report[name] = measure(folder, anchor, candidates, models, args.all_candidates)
            features.to_csv(evaluation.ARCHIVE.parent / f'{name}_{suffix}.csv')
            print(name, {m: (round(perf['delta'], 6), perf['head_changes'])
                         for m, perf in report[name].items()}, flush=True)
    (evaluation.ARCHIVE.parent / f'{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
