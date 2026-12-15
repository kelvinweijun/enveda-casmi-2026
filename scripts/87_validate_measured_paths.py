"""Replay natural-product library matches with and without measured MS3 transitions."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.measured_paths import path_bank, score_paths
from casmi.scoring_identity import scored_rank

catalog = import_module('86_validate_mass_catalog')


def experiment(anchor, candidates, truth, baseline, method, slot):
    ranked = candidates.sort_values([method, 'ms2', 'smiles'], ascending=[False, False, True])
    ranked = ranked.drop_duplicates(['molecule_id', 'key'])
    ranks = {mid: scored_rank(rows.smiles.tolist()[:25], truth[mid])
             for mid, rows in ranked.groupby('molecule_id', sort=False)}
    output = dict(anchor)
    for mid, guesses in ranked.groupby('molecule_id', sort=False):
        top = guesses.iloc[0]
        runner = guesses[method].iat[1] if len(guesses) > 1 else 0.
        if top.ms2 < .45 or top.matched_peaks < 6 or top[method] - runner < .06:
            continue
        base = anchor[mid]
        keys = [catalog.identity(s) for s in base]
        if top.key in keys[:slot]:
            continue
        rest = [s for s, key in zip(base[1:], keys[1:]) if key != top.key]
        rest.insert(slot - 2, top.smiles)
        output[mid] = (base[:1] + rest)[:25]
    new, result = catalog.measure(anchor, baseline, output, truth)
    result['library_top_one'] = sum(rank == 1 for rank in ranks.values())
    result['library_top25'] = sum(rank > 0 for rank in ranks.values())
    return new, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mgf', nargs='+', type=Path, required=True)
    cli.add_argument('--out', type=Path, default=ROOT / 'analog_research/msnlib')
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    bank = path_bank(args.mgf)
    chains = sum(bool(len(row[4])) for row in bank)
    if len(bank) < 25 or chains < 25:
        raise ValueError(f'Check MSnLib fields. Loaded {len(bank)} MS2 and {chains} MS3 structure-adduct groups.')
    print('Loaded', len(bank), 'structure-adduct groups with measured MS2 and', chains, 'with MS3 pathways', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'reference': {'structure_adduct_groups': len(bank), 'groups_with_paths': chains}}
    for name, folder, query, anchor in catalog.panels():
        truth = catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN, query)
        baseline = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
        rows = score_paths(query, bank)
        rows['key'] = rows.smiles.map(catalog.identity)
        rows['ms2_plus_path'] = rows.ms2 + .12 * np.tanh(rows.path / .65)
        rows['ms2_plus_unordered'] = rows.ms2 + .12 * np.tanh(rows.unordered / .65)
        valid = rows.loc[rows.key.map(lambda key: key[1] is not None)]
        frame = pd.DataFrame(dict(anchor=baseline))
        panels = {'queries_with_controls': int(valid.molecule_id.nunique()),
                  'queries_with_measured_paths': int(valid.loc[valid.edges_available.gt(0), 'molecule_id'].nunique())}
        for method in ('ms2', 'ms2_plus_unordered', 'ms2_plus_path'):
            for slot in (2, 25):
                policy = f'{method}_r{slot}'
                frame[policy], panels[policy] = experiment(anchor, valid, truth, baseline, method, slot)
        frame.to_csv(args.out / f'{name}_paired_ranks.csv')
        report[name] = panels
        print(name, {k: (round(v['delta'], 6), v['wins'], v['losses']) for k, v in panels.items()
                     if isinstance(v, dict)}, flush=True)
    (args.out / 'measured_path_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
