"""Measure selective identification on fresh natural products with and without correct reference spectra."""
from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from casmi.chemistry import TEST_ADDUCTS, metric_key_cached
from casmi.reference_consensus import choose_proposal, scan_library


def natural_panel(args, groups, id_table):
    shadow = pd.read_parquet(args.shadow / 'effective_query_spectra.parquet')
    shadow_truth = import_module('40_validate_reference_consensus').recover_labels(args.train, shadow, groups)
    archive_keys = set(json.loads((args.archive / 'labels.json').read_text(encoding='utf-8')).values())
    used = {x[1] for x in shadow_truth.values()} | set(id_table.loc[id_table.scorer_key.isin(archive_keys)
                                                                   | id_table.inchikey14.isin(archive_keys), 'identity_group'])
    raw = pd.read_parquet(args.train, filters=[('ingest_lib', '==', 'enveda-np-examples')],
                          columns=['inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode',
                                   'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'])
    raw['group'] = raw.inchikey14.map(groups)
    if raw.group.isna().any():
        raise ValueError('Missing identity mapping for natural products')
    raw = raw.loc[~raw.group.isin(used) & raw.adduct.isin(TEST_ADDUCTS)].copy()
    observations, labels = [], {}
    for group, rows in raw.groupby('group', sort=True):
        # An alias group can contain alternative supplied SMILES. Use one labelled raw identity per query.
        raw_id = rows.inchikey14.value_counts().index[0]
        rows = rows.loc[rows.inchikey14.eq(raw_id)]
        targets = {metric_key_cached(s) for s in rows.normalized_smiles.unique()}
        if len(targets) != 1 or None in targets:
            continue
        chosen = rows.iloc[np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)].copy()
        mid = f'np_confirm_{len(labels):04d}'
        chosen['molecule_id'] = mid
        chosen['spectrum_id'] = [f'{mid}_{i}' for i in range(len(chosen))]
        labels[mid] = (targets.pop(), int(group))
        observations.append(chosen.drop(columns=['group', 'normalized_smiles', 'inchikey14']))
    if set(g for _, g in labels.values()) & used:
        raise RuntimeError('The independent confirmation includes development identities')
    return pd.concat(observations, ignore_index=True), labels, len(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'tools/_compdl/train.parquet')
    parser.add_argument('--groups', type=Path, default=ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet')
    parser.add_argument('--shadow', type=Path, default=ROOT / 'anchor_control_results/shadow')
    parser.add_argument('--archive', type=Path, default=ROOT / 'tools/_valmist')
    parser.add_argument('--out', type=Path, default=ROOT / 'anchor_control_results/natural_confirmation')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    args.out.mkdir(exist_ok=True, parents=True)
    mapping = pd.read_parquet(args.groups, columns=['inchikey14', 'scorer_key', 'identity_group'])
    groups = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    if not groups.index.is_unique:
        raise ValueError('Inconsistent raw-identity aliases')
    query, truth, excluded = natural_panel(args, groups, mapping)
    print(f'{len(truth)} fresh natural products, {len(query)} scans, {excluded} development identity groups excluded', flush=True)
    pairs, stats = scan_library(args.train, query, exclude_sources=['enveda-np-examples', 'enveda-180'], exclude_copies=True)
    alias = pairs.raw_key.map(groups)
    if alias.isna().any():
        raise RuntimeError('Unmapped reference group')
    targets = {x[1] for x in truth.values()}
    records = []
    summary = dict(queries=len(truth), distinct_observations=len(query), development_groups_excluded=excluded,
                   rdkit=rdBase.rdkitVersion, search=stats, by_regime={})
    for regime, allowed in [('outside_query_sources', pairs), ('without_panel_identities', pairs.loc[~alias.isin(targets)])]:
        by_mid = dict(tuple(allowed.groupby('molecule_id', sort=False)))
        summary['by_regime'][regime] = {}
        for rule in ('team_cosine', 'entropy_consensus', 'cross_adduct'):
            guessed = correct = 0
            for mid, (key, _) in truth.items():
                # Pre-ranking precision, including outsiders; no hidden anchor confidence is assumed.
                hit = choose_proposal(by_mid[mid], 0.0, rule) if mid in by_mid else None
                called = hit is not None
                right = bool(called and hit[0] == key)
                guessed += int(called)
                correct += int(right)
                records.append((mid, regime, rule, called, right))
            result = dict(calls=guessed, correct=correct, wrong=guessed - correct, abstentions=len(truth) - guessed,
                          precision=correct / guessed if guessed else None, coverage=guessed / len(truth))
            if guessed:
                from scipy.stats import binomtest
                interval = binomtest(correct, guessed).proportion_ci(method='wilson')
                result['precision_ci95'] = [float(interval.low), float(interval.high)]
            summary['by_regime'][regime][rule] = result
            print(regime, rule, json.dumps(result), flush=True)
    pd.DataFrame(records, columns=['molecule_id', 'regime', 'rule', 'called', 'correct']).to_csv(args.out / 'calls.csv', index=False)
    (args.out / 'report.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
