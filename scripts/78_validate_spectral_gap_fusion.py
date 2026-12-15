"""Test whether new spectral scores help when a candidate lacks a simulator score."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.shortlist_ranking import FEATURES

calibration = import_module('72_calibrate_shortlist_ranking')
replay = import_module('68_validate_isomer_ranker')
GAPS = ['formula_forward', 'direct_matcher']


def panel(name, folder):
    pairs, baseline = calibration.panel(name, folder)
    work, _, answers = replay.read_panel(name)
    frozen = pd.read_parquet(work / 'frozen_candidate_evidence.parquet',
                             columns=['molecule_id', 'smiles', 'ice', 'gl'])
    seen = {(row.molecule_id, row.smiles) for row in frozen.itertuples(index=False)
            if row.ice > 0 or row.gl > 0}
    pairs['missing_simulation'] = [(mid, answers[mid][0]) not in seen or (mid, answers[mid][rank - 1]) not in seen
                                   for mid, rank in pairs[['molecule_id', 'rank']].itertuples(index=False, name=None)]
    for feature, arm in [('formula_forward', 'same_formula'), ('direct_matcher', 'direct_matcher')]:
        src = calibration.WORK / f'{name}_{arm}_scores.parquet'
        costs = pd.read_parquet(src, columns=['molecule_id', 'rank', 'analogue', 'control', 'eligible'])
        heads = costs.loc[costs['rank'].eq(1)].set_index('molecule_id')
        for label, column in [(feature, 'analogue'), (f'{feature}_control', 'control')]:
            costs[label] = (costs[column] - costs.molecule_id.map(heads[column])).where(costs.eligible, 0.)
        pairs = pairs.merge(costs[['molecule_id', 'rank', feature, f'{feature}_control']],
                            on=['molecule_id', 'rank'], validate='one_to_one')
    return pairs, baseline


def main():
    data = {k: panel(k, folder) for k, folder in replay.PANELS.items()}
    report = {}
    for train, test in [('development', 'independent'), ('independent', 'development')]:
        fit, _ = data[train]
        test_rows, baseline = data[test]
        report[test] = {}
        for arm in ('stage', 'all_spectra', 'missing_simulation'):
            columns = FEATURES if arm == 'stage' else FEATURES + GAPS
            fitted = fit.copy()
            rows = test_rows.copy()
            controls = [f'{feature}_control' for feature in GAPS]
            if arm == 'missing_simulation':
                for frame in (fitted, rows):
                    frame.loc[~frame.missing_simulation, GAPS + controls] = 0.
            model, informative = calibration.fit(fitted, columns)
            placebo = rows.copy()
            placebo[GAPS] = placebo[controls].to_numpy()
            report[test][arm] = dict(real=calibration.score(calibration.predict(model, rows, columns), baseline),
                                     placebo=calibration.score(calibration.predict(model, placebo, columns), baseline),
                                     missing_simulation_pairs=int(rows.missing_simulation.sum()),
                                     fit_pairs=len(informative))
            print(test, arm, report[test][arm]['real']['delta'], flush=True)
    (calibration.WORK / 'spectral_gap_transfer.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
