"""Measure exact identity recovery from positional edits to the scored shortlist."""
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
from casmi.positional_isomers import proposal_rows
from casmi.scoring_identity import composition, connectivity, scored_rank

replay = import_module('68_validate_isomer_ranker')
outputs = ROOT / 'analog_research'


def panels(shadow):
    if shadow is None:
        for name in replay.PANELS:
            yield name, *replay.read_panel(name)
    else:
        query = pd.read_parquet(shadow / 'effective_query_spectra.parquet')
        anchor = pd.read_csv(shadow / 'shadow_anchor.csv', dtype=str).set_index('molecule_id').smiles
        yield 'archive', shadow, query, anchor.str.split(';').to_dict()


def ranked_proposals(rows, query):
    import torch
    from casmi.energy_spectrum import score_model as forward_scores
    from casmi.isomer_matcher import score_model as direct_scores

    torch.set_num_threads(2)
    candidates = rows.groupby('molecule_id', sort=False).smiles.agg(list).to_dict()
    for name, scorer, ckpt in [
        ('forward', forward_scores, outputs / 'isomer_model/energy_forward.pt'),
        ('direct', direct_scores, outputs / 'direct_isomer/isomer_matcher.pt'),
    ]:
        evidence = scorer(candidates, query, ckpt)
        evidence = evidence[['molecule_id', 'smiles', 'analogue', 'control']].rename(
            columns={'analogue': name, 'control': f'{name}_control'})
        rows = rows.merge(evidence, on=['molecule_id', 'smiles'], validate='one_to_one')
        print(name, 'scored', len(rows), 'proposals', flush=True)
    # Percentile ranks compare models with different score scales on the same candidate set.
    columns = ['prior', 'forward', 'direct', 'forward_control', 'direct_control']
    rank = rows.groupby('molecule_id', sort=False)[columns].rank(pct=True)
    rows['spectrum'] = (.30 * rank.prior + .35 * rank.forward + .35 * rank.direct)
    rows['placebo'] = (.30 * rank.prior + .35 * rank.forward_control + .35 * rank.direct_control)
    return rows


def measure(rows, truth, known):
    scores = known.copy()
    identities = rows.smiles.map(lambda s: (composition(s), connectivity(s)))
    correct = pd.Series([key == truth[mid] for mid, key in zip(rows.molecule_id, identities)], index=rows.index,
                        dtype=bool)
    for method in ('prior', 'spectrum', 'placebo'):
        if method not in rows:
            continue
        order = rows.sort_values(['molecule_id', method, 'smiles'], ascending=[True, False, True]).copy()
        order['new_rank'] = order.groupby('molecule_id').cumcount() + 1
        wins = order.loc[correct]
        scores[method] = wins.set_index('molecule_id').new_rank.reindex(known.index, fill_value=0)
    report = {}
    for source, subset in [('all', scores), *scores.groupby('source')]:
        report[source] = dict(molecules=len(subset), correct_existed=int(subset.anchor_rank.gt(0).sum()),
                              proposed_queries=int(subset.proposals.gt(0).sum()), arms={})
        for method in ('prior', 'spectrum', 'placebo'):
            if method not in subset:
                continue
            rank = subset[method]
            top25 = rank.between(1, 25)
            report[source]['arms'][method] = dict(recovered_any=int(rank.gt(0).sum()),
                                                   recovered_top25=int(top25.sum()), rank1=int(rank.eq(1).sum()),
                                                   recovered_actual_misses=int((top25 & subset.anchor_rank.eq(0)).sum()),
                                                   mrr25=float((1 / rank.where(top25, np.inf)).mean()))
    return scores, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shadow', type=Path)
    parser.add_argument('--rank-generated', action='store_true')
    parser.add_argument('--out', type=Path, default=outputs / 'positional_isomers')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    args.out.mkdir(exist_ok=True, parents=True)
    for name, folder, query, anchor in panels(args.shadow):
        known = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id')[['source', 'anchor_rank']]
        smiles = replay.indexed.resolve_smiles(replay.bench.TRAIN, query)
        truth = {mid: (composition(s), connectivity(s)) for mid, s in smiles.items()}
        stripped = {}
        for mid, guesses in anchor.items():
            if scored_rank(guesses[:25], smiles[mid]) != known.at[mid, 'anchor_rank']:
                raise ValueError('The unchanged shortlist disagrees with the scored pipeline')
            # Hide correct structures only in the benchmark to measure recovery from an incomplete shortlist.
            stripped[mid] = [s for s in guesses if (composition(s), connectivity(s)) != truth[mid]]
        rows = proposal_rows(stripped)
        known['proposals'] = rows.groupby('molecule_id').size().reindex(known.index, fill_value=0)
        print(name, 'generated', len(rows), 'positional variants', flush=True)
        if args.rank_generated and not rows.empty:
            rows = ranked_proposals(rows, query)
        scores, report = measure(rows, truth, known)
        rows.to_parquet(args.out / f'{name}_candidates.parquet', index=False)
        scores.to_csv(args.out / f'{name}_ranks.csv')
        (args.out / f'{name}_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(name, json.dumps(report['all']), flush=True)


if __name__ == '__main__':
    main()
