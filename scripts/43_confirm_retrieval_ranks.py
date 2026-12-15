"""Test reference placement on the disjoint, all-timsTOF subset of the older ranked archive."""
from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from casmi.chemistry import metric_key_cached
from casmi.reference_consensus import apply_policy, scan_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'tools/_compdl/train.parquet')
    parser.add_argument('--archive', type=Path, default=ROOT / 'tools/_valmist')
    parser.add_argument('--groups', type=Path, default=ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet')
    parser.add_argument('--shadow', type=Path, default=ROOT / 'anchor_control_results/shadow')
    parser.add_argument('--out', type=Path, default=ROOT / 'anchor_control_results/archive_retrieval')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    args.out.mkdir(exist_ok=True, parents=True)
    evaluate = import_module('40_validate_reference_consensus')
    query = pd.read_parquet(args.archive / 'val_test.parquet')
    keep = query.groupby('molecule_id').instrument_type.agg(lambda s: s.eq('timsTOF').all())
    query = query.loc[query.molecule_id.isin(keep.index[keep])].copy()
    query['molecule_id'] = query.molecule_id.astype(str)
    mapping = pd.read_parquet(args.groups, columns=['inchikey14', 'scorer_key', 'identity_group'])
    groups = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    prior = evaluate.recover_labels(args.train, pd.read_parquet(args.shadow / 'effective_query_spectra.parquet'), groups)
    former_groups = {v[1] for v in prior.values()}
    load = lambda name: json.loads((args.archive / name).read_text(encoding='utf-8'))
    old_truth, guesses, keys = load('labels.json'), load('cands.json'), load('cand_keys.json')
    truth, raw_ranks = {}, {}
    for mid in query.molecule_id.unique():
        k = old_truth[mid]
        known = mapping.loc[mapping.inchikey14.eq(k) | mapping.scorer_key.eq(k)]
        if known.identity_group.nunique() != 1:
            raise RuntimeError('Cannot resolve the archived label to one identity group')
        group = int(known.identity_group.iloc[0])
        if group in former_groups:
            raise RuntimeError('The confirmation panel overlaps development')
        rank = keys[mid].index(k) + 1 if k in keys[mid][:25] else 0
        if rank:
            key = metric_key_cached(guesses[mid][rank - 1])
            if key not in set(known.scorer_key):
                raise ValueError('Archived truth and alias-group SMILES disagree')
        elif known.scorer_key.nunique() == 1:
            key = known.scorer_key.iloc[0]
        else:
            raise ValueError('Ambiguous canonical key for absent archived truth')
        truth[mid] = (key, group)
        raw_ranks[mid] = rank
    pairs, stats = scan_library(args.train, query, exclude_sources=['enveda-np-examples', 'enveda-180'], exclude_copies=True)
    # The comparison is cross-instrument as well as excluding the two query-domain libraries.
    pairs = pairs.loc[~pairs.same_instrument].copy()
    aliases = pairs.raw_key.map(groups)
    if aliases.isna().any():
        raise RuntimeError('Reference candidates missing from the alias table')
    anchor = pd.DataFrame([(m, ';'.join(guesses[m])) for m in truth], columns=['molecule_id', 'smiles'])
    anchor_rank = evaluate.ranks(anchor, truth, {})
    table = pd.DataFrame({'anchor': anchor_rank})
    report = dict(queries=len(truth), spectra=len(query), rdkit=rdBase.rdkitVersion, search=stats,
                  archive_raw_rank_disagreements=int((anchor_rank != pd.Series(raw_ranks).reindex(anchor_rank.index)).sum()),
                  incumbent_library_confidence='unavailable, gate evaluated at zero for all policies', results={})
    panel_groups = {v[1] for v in truth.values()}
    for regime, matches in [('outside_query_sources', pairs), ('without_panel_identities', pairs.loc[~aliases.isin(panel_groups)])]:
        report['results'][regime] = {}
        for policy in ('team_cosine', 'entropy_consensus', 'cross_adduct', 'entropy_rank2'):
            output, events = apply_policy(anchor, matches, {}, policy)
            ranks = evaluate.ranks(output, truth, {}).reindex(table.index)
            changed = pd.Series(table.index.isin([x['molecule_id'] for x in events]), index=table.index)
            if policy == 'entropy_rank2' and not output.smiles.str.split(';').str[0].equals(anchor.smiles.str.split(';').str[0]):
                raise RuntimeError('Rank-2 placement changed the head of a list')
            result = evaluate.summarize(anchor_rank, ranks, changed)
            table[f'{regime}_{policy}'] = ranks
            report['results'][regime][policy] = result
            print(regime, policy, json.dumps(result), flush=True)
    table.to_csv(args.out / 'ranks.csv', index_label='molecule_id')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
