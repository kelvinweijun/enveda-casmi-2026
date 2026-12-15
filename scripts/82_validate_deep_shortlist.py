"""Replay deep promotions with locked weights and two out-of-fold calibrators."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.deep_ranking import deep_features, place_deep
from casmi.scoring_identity import scored_rank
from casmi.shortlist_ranking import FEATURES, PROMOTION_THRESHOLD, propose_promotions

calibration = import_module('72_calibrate_shortlist_ranking')
replay = import_module('68_validate_isomer_ranker')
ARCHIVE = ROOT / 'analog_research/archive_replay/scored'


def lists(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.str.split(';').to_dict()


def replay_panel(name, folder, model, locked, retain_head=False):
    current = lists(folder / 'shadow_anchor.csv')
    old_file = folder / 'submission_before_vt.csv'
    if not old_file.exists():
        old_file = folder / 'layers/submission_before_vt.csv'
    before = lists(old_file)
    evidence = pd.read_parquet(folder / 'frozen_candidate_evidence.parquet')
    known = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id')
    if retain_head:
        calibrated = current
        prior_rank = known.anchor_rank
    elif name == 'archive':
        calibrated = lists(folder / 'shadow_calibrated.csv')
        prior_rank = known.calibrated_rank
    else:
        retained = pd.read_csv(calibration.WORK / f'{name}_stage_calibration.csv')
        retained = retained.loc[retained.probability.ge(PROMOTION_THRESHOLD)]
        calibrated = place_deep(current, retained, position=1)
        prior_rank = retained.set_index('molecule_id').new_rank.reindex(known.index).fillna(known.anchor_rank).astype(int)
    pairs = deep_features(current, before, evidence, calibrated)
    query = pd.read_parquet(folder / 'effective_query_spectra.parquet')
    truth = replay.indexed.resolve_smiles(replay.bench.TRAIN, query.loc[query.molecule_id.isin(pairs.molecule_id)])
    report = {}
    for option, trial in [('all', pairs), ('corroborated', pairs.loc[pairs.corroborated])]:
        if trial.empty:
            predicted = pd.DataFrame(columns=['molecule_id', 'rank'])
        elif model is None:
            predicted = propose_promotions(trial, locked)
        else:
            predicted = calibration.predict(model, trial, FEATURES).reset_index()
            predicted = predicted.loc[predicted.probability.ge(PROMOTION_THRESHOLD)]
        for position in (2,) if retain_head else (1, 2):
            estimates = place_deep(calibrated, predicted, position=position)
            new = prior_rank.copy()
            for m in predicted.molecule_id:
                if scored_rank(calibrated[m], truth[m]) != prior_rank[m]:
                    raise RuntimeError('The prior calibrated rank changed in the local replay')
                new[m] = scored_rank(estimates[m], truth[m])
            result = replay.bench.validation.summarize(prior_rank, new, prior_rank.index.isin(predicted.molecule_id))
            report[f'{option}_rank{position}'] = result
            print(name, option, position, 'changes', result['changed'], 'delta', result['delta'],
                  'wins', result['wins'], 'losses', result['losses'], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retain-head', action='store_true', help='Replay rank-two promotions directly on the scored parent')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    locked = json.loads((calibration.WORK / 'scoring_policy.json').read_text())
    panels = {k: calibration.panel(k, folder)[0] for k, folder in replay.PANELS.items()}
    report = {}
    for fit, test in [('independent', 'development'), ('development', 'independent')]:
        model, _ = calibration.fit(panels[fit], FEATURES)
        folder = ROOT / 'anchor_control_results' / replay.PANELS[test]
        report[test] = replay_panel(test, folder, model, locked, retain_head=args.retain_head)
    report['archive'] = replay_panel('archive', ARCHIVE, None, locked, retain_head=args.retain_head)
    filename = 'deep_rank_two_transfer.json' if args.retain_head else 'deep_shortlist_transfer.json'
    (ARCHIVE.parent / filename).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
