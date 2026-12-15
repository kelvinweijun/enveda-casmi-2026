"""Replay label-free batch mass calibration on fixed parent and full-catalogue predictions."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.mass_calibration import SHIFT, calibrated_ranks, candidate_mass, fit_calibration
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'mass_calibration'
paired = import_module('106_validate_reference_margins').paired


def panels():
    history = import_module('86_validate_mass_catalog')
    record = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
    for name, _, query, anchor in history.panels():
        truth = record.loc[record.panel.eq(name), 'answer'].copy()
        truth.index = truth.index.str.split('/', n=1).str[1]
        yield name, query, anchor, truth
    for name, folder, ranks, arm in [
            ('GNPS', 'external_structure_benchmark', 'full_pubchem/documented/rankings.json', 'observed_search'),
            ('MassBank', 'massbank_external_panel', 'pubchem_confirmation/rankings.json', 'observed_documented')]:
        query = pd.read_parquet(DATA / folder / 'queries.parquet')
        truth = pd.read_parquet(DATA / folder / 'truth.parquet').normalized_smiles
        stored = json.loads((DATA / ranks).read_bytes())
        yield name, query, {m: stored[m][arm] for m in truth.index}, truth


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    report = {}
    for name, query, anchor, truth in panels():
        parameters = fit_calibration(query, anchor)
        predictions = calibrated_ranks(anchor, parameters)
        # Evaluate only after calibrating and ranking without the answers.
        true_mass = parameters.molecule_id.map(truth.map(candidate_mass)) + parameters.adduct.map(SHIFT)
        parameters['observed_ppm'] = (parameters.precursor_mz / true_mass - 1.) * 1.e6
        calibrated = parameters.loc[parameters.references.gt(0)].copy()
        diagnostics = {'qualified_molecules': int(calibrated.molecule_id.nunique()), 'qualified_conditions': len(calibrated)}
        if len(calibrated):
            diagnostics['median_absolute_ppm'] = float(calibrated.observed_ppm.abs().median())
            diagnostics['corrected_median_absolute_ppm'] = float((calibrated.observed_ppm - calibrated.offset).abs().median())
        parameters.to_parquet(OUT / (name + '_errors.parquet'), index=False)
        table = pd.DataFrame({'parent': [scored_rank(anchor[m], s) for m, s in truth.items()]}, index=truth.index)
        outcomes = {}
        for arm, orders in predictions.items():
            table[arm] = table.parent.copy()
            changed = 0
            for mid, order in orders.items():
                if order == anchor[mid]:
                    continue
                changed += 1
                if sorted(order) != sorted(anchor[mid]) or (arm != 'two_adducts' and order[:1] != anchor[mid][:1]):
                    raise ValueError('Mass reranking broke protected ranks')
                table.at[mid, arm] = scored_rank(order, truth[mid])
            outcomes[arm] = dict(paired(table.parent, table[arm]), changed=changed)
        outcomes['adjusted_vs_raw'] = paired(table.raw, table.adjusted)
        report[name] = dict(calibration=diagnostics, outcomes=outcomes)
        table.to_parquet(OUT / (name + '_ranks.parquet'))
        print(name, diagnostics, {k: (round(r['delta'], 6), r['wins'], r['losses']) for k, r in outcomes.items()}, flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
