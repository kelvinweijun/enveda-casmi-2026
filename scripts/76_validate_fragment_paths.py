"""Test whether nested fragment evidence improves the fixed stage-ranker design."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fragment_evidence import SUPPORTED_ADDUCTS
from casmi.fragment_paths import FIELDS, observed_peaks, spectrum_evidence
from casmi.shortlist_ranking import FEATURES

calibration = import_module('72_calibrate_shortlist_ranking')
replay = import_module('68_validate_isomer_ranker')


def query_evidence(pairs, query, answers):
    scans = query.loc[query.adduct.isin(SUPPORTED_ADDUCTS)].reset_index(drop=True)
    observed = [observed_peaks(row) for row in scans.itertuples(index=False)]
    adduct = scans.adduct.to_numpy()
    masses = scans.precursor_mz.to_numpy()
    ids = scans.molecule_id.to_numpy()
    rows = []
    for mid, candidates in pairs.groupby('molecule_id', sort=False):
        used = np.flatnonzero(ids == mid)
        actual = [observed[j] for j in used]
        donors = []
        for idx in used:
            options = np.flatnonzero((ids != mid) & (adduct == adduct[idx]))
            if len(options):
                donor = options[np.argmin(np.abs(masses[options] - masses[idx]))]
                donors.append(observed[donor])
        head = spectrum_evidence(answers[mid][0], actual)
        head_control = spectrum_evidence(answers[mid][0], donors)
        for rank in candidates['rank']:
            smiles = answers[mid][rank - 1]
            real_gap = spectrum_evidence(smiles, actual) - head
            placebo_gap = spectrum_evidence(smiles, donors) - head_control
            rows.append((mid, rank, *real_gap, *placebo_gap))
    return pd.DataFrame(rows, columns=['molecule_id', 'rank', *FIELDS, *[f'{f}_control' for f in FIELDS]])


def main():
    RDLogger.DisableLog('rdApp.*')
    out = ROOT / 'analog_research/fragment_paths'
    out.mkdir(exist_ok=True)
    data = {}
    for name, folder in replay.PANELS.items():
        pairs, baseline = calibration.panel(name, folder)
        _, query, answers = replay.read_panel(name)
        evidence = query_evidence(pairs, query, answers)
        rows = pairs.merge(evidence, on=['molecule_id', 'rank'], validate='one_to_one')
        if len(rows) != len(pairs):
            raise ValueError('Evidence must cover every evaluated candidate pair')
        rows.to_parquet(out / f'{name}_evidence.parquet', index=False)
        data[name] = (rows, baseline)
        print(name, 'scored pairs', len(rows), flush=True)
    report = {}
    for train, test in [('development', 'independent'), ('independent', 'development')]:
        report[test] = {}
        rows, baseline = data[test]
        for name, features in [('stage', FEATURES), ('coverage', FEATURES + FIELDS[:1]),
                               ('nested', FEATURES + FIELDS)]:
            fitted, informative = calibration.fit(data[train][0], features)
            wrong = rows.copy()
            wrong[FIELDS] = wrong[[f'{f}_control' for f in FIELDS]].to_numpy()
            real = calibration.predict(fitted, rows, features)
            placebo = calibration.predict(fitted, wrong, features)
            report[test][name] = dict(real=calibration.score(real, baseline),
                                      placebo=calibration.score(placebo, baseline),
                                      fit_pairs=len(informative))
            print(test, name, report[test][name]['real']['delta'], flush=True)
    (out / 'transfer_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
