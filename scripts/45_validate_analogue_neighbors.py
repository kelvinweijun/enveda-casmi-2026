"""Develop an analogue ranker on the archive, then replay a fixed policy on the scored Kaggle pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import features, reorder, search
from casmi.chemistry import metric_key_cached

validation = import_module('40_validate_reference_consensus')
TRAIN = ROOT / 'tools/_compdl/train.parquet'
CATALOG = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
ARCHIVE = ROOT / 'tools/_valmist'
SHADOW = ROOT / 'anchor_control_results/shadow495'
OUT = ROOT / 'analog_research/neighbors'
MARGINS = (.04, .08, .12)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def catalog():
    return pd.read_parquet(CATALOG, columns=['identity_group', 'inchikey14', 'scorer_key', 'smiles'])


def panel_search(out):
    mapping = catalog()
    raw = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    query = pd.read_parquet(SHADOW / 'effective_query_spectra.parquet')
    targets = validation.recover_labels(TRAIN, query, raw)
    shadow_groups = {val[1] for val in targets.values()}
    archive = pd.read_parquet(ARCHIVE / 'val_test.parquet')
    truth = read_json(ARCHIVE / 'labels.json')
    candidates = read_json(ARCHIVE / 'cands.json')
    keys = read_json(ARCHIVE / 'cand_keys.json')
    known = mapping.loc[mapping.inchikey14.isin(set(truth.values())) | mapping.scorer_key.isin(set(truth.values()))]
    archive_groups = set()
    for mid, target in truth.items():
        rows = known.loc[known.inchikey14.eq(target) | known.scorer_key.eq(target)]
        if rows.identity_group.nunique() != 1:
            raise ValueError(f'Ambiguous archive identity for {mid}')
        group = int(rows.identity_group.iat[0])
        if group in shadow_groups:
            raise ValueError('Development and confirmation identities overlap')
        archive_groups.add(group)
        if target in keys[mid]:
            metric = metric_key_cached(candidates[mid][keys[mid].index(target)])
        else:
            metric = metric_key_cached(rows.loc[rows.inchikey14.eq(target), 'smiles'].iloc[0]
                                       if rows.inchikey14.eq(target).any() else rows.smiles.iat[0])
        if not metric:
            raise ValueError(f'Invalid development label for {mid}')
        targets[mid] = (metric, group, 'archive')
    joint = pd.concat([archive, query], ignore_index=True)
    if joint.spectrum_id.duplicated().any():
        raise ValueError('Panels have duplicate scan IDs')
    pairs, stats = search(TRAIN, mapping, joint, shadow_groups | archive_groups)
    if set(pairs.reference) & (shadow_groups | archive_groups) or set(pairs.control) & (shadow_groups | archive_groups):
        raise RuntimeError('A held-out reference escaped the group purge')
    pairs.to_parquet(out / 'analogue_hits.parquet', index=False)
    labels = pd.DataFrame.from_dict(targets, orient='index', columns=['metric_identity', 'identity_group', 'source'])
    labels.rename_axis('molecule_id').to_csv(out / 'evaluation_labels.csv')
    (out / 'search_receipt.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)


def evaluate(frame, truth, key_map, margin, lock, evidence):
    @lru_cache(maxsize=None)
    def key(s):
        return key_map.get(s) or metric_key_cached(s)

    records = []
    for mid, rows in frame.groupby('molecule_id', sort=False):
        rows = rows.sort_values('rank')
        order = reorder(rows, evidence, margin, lock)
        expected = truth.loc[mid, 'metric_identity']
        accepted = {r.rank for r in rows.itertuples(index=False) if key(r.smiles) == expected}
        proposal = next((i for i, r in enumerate(order, 1) if r in accepted), 0)
        records.append((mid, min(accepted, default=0), proposal,
                        order != rows['rank'].tolist(), truth.loc[mid, 'source']))
    paired = pd.DataFrame(records, columns=['molecule_id', 'anchor', 'proposed', 'changed', 'source']).set_index('molecule_id')
    return paired, validation.summarize(paired.anchor, paired.proposed, paired.changed)


def inputs(shadow=None):
    if shadow is None:
        candidates = read_json(ARCHIVE / 'cands.json')
        query = pd.read_parquet(ARCHIVE / 'val_test.parquet')
    else:
        candidates = pd.read_csv(shadow / 'shadow_anchor.csv', dtype=str, keep_default_na=False)
        if not candidates.molecule_id.is_unique:
            raise ValueError('Duplicate query in the Kaggle ranked lists')
        query = pd.read_parquet(shadow / 'effective_query_spectra.parquet')
        matched = pd.read_parquet(SHADOW / 'effective_query_spectra.parquet')
        for data in (query, matched):
            data.sort_values('spectrum_id', inplace=True)
            data.reset_index(drop=True, inplace=True)
        for col in ('molecule_id', 'spectrum_id', 'adduct', 'precursor_mz'):
            pd.testing.assert_series_equal(query[col], matched[col])
        for col in ('ms2_mzs', 'ms2_normalized_intensities'):
            if any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(query[col], matched[col])):
                raise ValueError('Confirmation queries changed their experimental spectra')
        candidates = {m: s.split(';')[:25] for m, s in candidates.itertuples(index=False, name=None)}
        if set(candidates) != set(query.molecule_id):
            raise ValueError('Query coverage differs from ranked file')
    return candidates, query


def build_frame(out, shadow=None):
    mapping = catalog()
    pairs = pd.read_parquet(out / 'analogue_hits.parquet')
    candidates, _ = inputs(shadow)
    return features(candidates, pairs[pairs.molecule_id.isin(candidates)], mapping), dict(zip(mapping.smiles, mapping.scorer_key))


def calibrate(out, scores=None, labels_dir=None):
    frame, keys = scores if scores is not None else build_frame(out)
    frame.to_parquet(out / 'archive_features.parquet', index=False)
    truth = pd.read_csv((labels_dir or out) / 'evaluation_labels.csv').set_index('molecule_id')
    records = []
    for lock in (0, 1):
        for margin in MARGINS:
            _, real = evaluate(frame, truth, keys, margin, lock, 'analogue')
            _, random = evaluate(frame, truth, keys, margin, lock, 'control')
            records.append(dict(margin=margin, lock=lock, real=real, shuffled=random))
            print(lock, margin, real, random['delta'], flush=True)
    # Select the margin on development data only. The untouched scored-parent panel is the transfer test.
    eligible = [r for r in records if r['real']['changed'] >= 6 and r['real']['delta'] > r['shuffled']['delta']]
    selected = max(eligible or records, key=lambda r: r['real']['delta'])
    policy = dict(margin=selected['margin'], lock=selected['lock'], development=selected['real'],
                  above_shuffled=selected['real']['delta'] > selected['shuffled']['delta'], comparisons=records)
    (out / 'frozen_policy.json').write_text(json.dumps(policy, indent=2) + '\n')


def confirm(out, shadow, name, scores=None, labels_dir=None):
    policy = read_json(out / 'frozen_policy.json')
    frame, keys = scores if scores is not None else build_frame(out, shadow)
    frame.to_parquet(out / f'{name}_features.parquet', index=False)
    truth = pd.read_csv((labels_dir or out) / 'evaluation_labels.csv').set_index('molecule_id')
    saved = pd.read_csv(shadow / 'shadow_query_ranks.csv').set_index('molecule_id')
    report = {}
    for evidence in ('analogue', 'control'):
        paired, score = evaluate(frame, truth, keys, policy['margin'], policy['lock'], evidence)
        if not paired.anchor.sort_index().equals(saved.anchor_rank.sort_index()):
            raise ValueError('Official shadow ranks could not be reproduced')
        report[evidence] = {'all': score}
        for source, part in paired.groupby('source'):
            report[evidence][source] = validation.summarize(part.anchor, part.proposed, part.changed)
        paired.to_csv(out / f'{name}_{evidence}_ranks.csv')
    print(json.dumps(report), flush=True)
    (out / f'{name}_report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['search', 'calibrate', 'confirm'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--shadow', type=Path, default=SHADOW)
    parser.add_argument('--name', default='shadow495')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == 'search':
        panel_search(args.out)
    elif args.action == 'calibrate':
        calibrate(args.out)
    else:
        confirm(args.out, args.shadow, args.name)
