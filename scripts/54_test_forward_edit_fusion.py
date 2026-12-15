"""Test an independent forward model as a tie-breaker for proposed structural edit sites."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import metric_key_cached
from casmi.forward_spectrum import score_model

bench = import_module('45_validate_analogue_neighbors')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'analog_research/forward')
    parser.add_argument('--prospective', action='store_true')
    parser.add_argument('--energy-model', action='store_true')
    parser.add_argument('--screening-reference',action='store_true')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    if args.energy_model and args.screening_reference:
        parser.error('Compare the expanded reference bank using the pinned ridge coefficients')
    name_out = 'screening_forward_edits' if args.screening_reference else ('energy_edits' if args.energy_model else 'forward_edits')
    out = ROOT / 'analog_research' / name_out
    out.mkdir(exist_ok=True)
    table = bench.catalog()
    if args.prospective:
        challenge = import_module('49_challenge_spectral_edits')
        full = pd.read_parquet(bench.CATALOG, columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
        old = set(pd.read_csv(bench.OUT / 'evaluation_labels.csv').identity_group)
        query, labels = challenge.make_queries(full, old)
        receipt_name = 'energy_training.json' if args.energy_model else 'forward_training.json'
        receipt = json.loads((args.models / receipt_name).read_text())
        if not (old | set(labels.group)).issubset(receipt.get('withheld_groups', [])):
            raise ValueError('The prospective evaluation requires weights fitted without these additional groups')
        truth = labels.set_index('molecule_id').rename(columns={'truth':'metric_identity'})
        proposals = pd.read_parquet(challenge.DEST / 'real_candidates.parquet')
        expected = pd.read_csv(challenge.DEST / 'paired_ranks.csv').set_index('molecule_id').real
        name = 'prospective'
    else:
        truth = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
        _, a = bench.inputs()
        _, b = bench.inputs(bench.SHADOW)
        query = pd.concat([a,b], ignore_index=True)
        d = ROOT / 'analog_research/targeted_edits'
        proposals = pd.read_parquet(d / 'generated.parquet')
        expected = pd.read_csv(d / 'shadow495_ranks.csv').set_index('molecule_id').generated_rank
        expected = expected.where(expected <= 25, 0)
        name = 'archive_and_shadow'
    cached_screening_keys = None
    if args.screening_reference:
        d = ROOT/'analog_research/energy_references'
        prefix = 'screening' if args.prospective else 'screening_archived'
        prior = pd.read_parquet(d/f'{prefix}_real_proposals.parquet')
        proposals = prior[['molecule_id','smiles','score','supporting_parents','edit']]
        cached_screening_keys = prior[['smiles','key']].drop_duplicates()
        matches = prior.loc[prior.key.eq(prior.molecule_id.map(truth.metric_identity)) & prior['rank'].le(25)]
        expected = matches.set_index('molecule_id')['rank'].reindex(truth.index,fill_value=0).astype('int64')
    lists = {m: rows.smiles.tolist() for m, rows in proposals.groupby('molecule_id',sort=False)}
    if args.energy_model:
        import torch
        from casmi.energy_spectrum import score_model as score_energy
        torch.set_num_threads(2)
        scores = score_energy(lists,query,args.models/'energy_forward.pt')
    else:
        scores = score_model(lists, query, args.models)
    merged = proposals.merge(scores[['molecule_id','smiles','analogue','control']], on=['molecule_id','smiles'],
                             how='left', validate='one_to_one')
    if merged[['analogue','control']].isna().any().any():
        raise ValueError('Missing predicted spectra')
    keys = dict(zip(table.smiles, table.scorer_key))
    if cached_screening_keys is not None:
        keys.update(zip(cached_screening_keys.smiles,cached_screening_keys.key))
    scored_path = out / f'{name}_scores.parquet'
    identity_cache = ROOT / 'analog_research/forward_edits' / f'{name}_scores.parquet'
    if identity_cache.exists():
        identities = pd.read_parquet(identity_cache, columns=['smiles','key']).drop_duplicates()
        if not identities.smiles.is_unique:
            raise RuntimeError('Conflicting cached scorer identities')
        keys.update(zip(identities.smiles, identities.key))
    for s in merged.smiles.unique():
        if s not in keys:
            keys[s] = metric_key_cached(s)
    merged['key'] = merged.smiles.map(keys)
    merged.to_parquet(scored_path, index=False)
    ranks = truth[['source']].copy()
    for variant in ('anchor','real_tie','control_tie','real_blend','control_blend'):
        arm = merged.copy()
        evidence = arm['analogue'] if variant.startswith('real') else arm.control
        arm['primary'] = arm.score + .20 * evidence if variant.endswith('blend') else arm.score
        arm['secondary'] = evidence if variant.endswith('tie') else 0.
        arm = arm.sort_values(['molecule_id','primary','secondary','smiles'], ascending=[True,False,False,True])
        arm = arm.dropna(subset=['key']).drop_duplicates(['molecule_id','key'])
        arm['position'] = arm.groupby('molecule_id').cumcount() + 1
        hit = arm.loc[(arm.position <= 25) & arm.key.eq(arm.molecule_id.map(truth.metric_identity))]
        ranks[variant] = ranks.index.map(hit.set_index('molecule_id').position).fillna(0).astype('int64')
    if not ranks.anchor.sort_index().equals(expected.sort_index()):
        raise ValueError('Could not reproduce prior generation ranks')
    report = {}
    for source, rows in ranks.groupby('source'):
        report[source] = {arm:bench.validation.summarize(rows.anchor, rows[arm], rows.anchor.ne(rows[arm]))
                          for arm in ('real_tie','control_tie','real_blend','control_blend')}
    (out / f'{name}_report.json').write_text(json.dumps(report, indent=2) + '\n')
    ranks.to_csv(out / f'{name}_ranks.csv')
    for source, scores in report.items():
        print(source, {k:round(s['delta'],5) for k,s in scores.items()}, flush=True)


if __name__ == '__main__':
    main()
