"""Replay a one-candidate positional-isomer backup using the mounted ridge scorer."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.edit_placement import apply
from casmi.positional_isomers import add_prior, proposal_rows, rank_with_ridge
from casmi.scoring_identity import composition, connectivity, scored_rank

positional = import_module('75_validate_positional_isomers')
replay = positional.replay
WORK = ROOT / 'analog_research'


def real_placement(anchor, rows, truth, known):
    report = {}
    for arm in ('spectrum', 'placebo'):
        first = rows.sort_values([arm, 'smiles'], ascending=[False, True]).drop_duplicates('molecule_id')
        additions = first.set_index('molecule_id').smiles.to_dict()
        guesses = {mid: apply(s, np.zeros(len(s)), [additions[mid]], 1, 0., True) if mid in additions else s
                   for mid, s in anchor.items()}
        if any(guesses[m][:min(24, len(s))] != s[:24] for m, s in anchor.items()):
            raise ValueError('The optional backup would change an earlier position')
        ranks = pd.Series({m: scored_rank(s, truth[m]) for m, s in guesses.items()}, dtype='int64')
        changed = pd.Series({m: s != anchor[m] for m, s in guesses.items()})
        report[arm] = replay.bench.validation.summarize(known.anchor_rank, ranks, changed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shadow', type=Path, help='Rerank genuine misses on a completed labeled research replay')
    parser.add_argument('--weights', type=Path, default=WORK / 'forward480')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out = WORK / 'positional_isomers'
    out.mkdir(exist_ok=True)
    for name, folder, query, anchor in positional.panels(args.shadow):
        prior = out / f'{name}_candidates.parquet'
        if args.shadow is None and not prior.is_file():
            continue
        baseline = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id')[['source', 'anchor_rank']]
        labels = replay.indexed.resolve_smiles(replay.bench.TRAIN, query)
        if args.shadow is None:
            rows = pd.read_parquet(prior, columns=['molecule_id', 'smiles', 'parent_rank', 'distance', 'parents'])
            rows = add_prior(rows)
        else:
            local_rank = pd.Series({mid: scored_rank(s[:25], labels[mid]) for mid, s in anchor.items()})
            if not local_rank.reindex(baseline.index).equals(baseline.anchor_rank):
                raise ValueError('Local structure equivalence differs from the archived baseline before placement')
            # A one-slot backup can only change the score of an absent answer or an answer at rank 25.
            exposed = baseline.index[baseline.anchor_rank.isin([0, 25])]
            rows = proposal_rows({mid: anchor[mid] for mid in exposed})
        baseline['proposals'] = rows.groupby('molecule_id').size().reindex(baseline.index, fill_value=0)
        with threadpool_limits(limits=2, user_api='blas'):
            ranked = rank_with_ridge(rows, query, args.weights, with_control=True)
        identities = {m: (composition(s), connectivity(s)) for m, s in labels.items()}
        _, report = positional.measure(ranked, identities, baseline)
        if args.shadow:
            report['scored_placement'] = real_placement(anchor, ranked, labels, baseline)
            report['rows_where_tail_can_change_score'] = len(exposed)
            report['genuine_misses'] = baseline.index[baseline.anchor_rank.eq(0)].tolist()
        (out / f'{name}_ridge_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(name, json.dumps(report['all']), flush=True)
        if args.shadow:
            print(name, json.dumps(report['scored_placement']), flush=True)


if __name__ == '__main__':
    main()
