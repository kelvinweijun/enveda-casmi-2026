"""Choose edit placement on the development archive and replay the frozen rule on held-out ranked lists."""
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
from casmi.edit_placement import apply, evidence

bench = import_module('45_validate_analogue_neighbors')
OUT = ROOT / 'analog_research/targeted_edits'


def run(action, shadow, name):
    RDLogger.DisableLog('rdApp.*')
    candidates, _ = bench.inputs(None if action == 'calibrate' else shadow)
    generated = pd.read_parquet(OUT / 'generated.parquet')
    by_mid = dict(tuple(generated.groupby('molecule_id', sort=False)))
    mapping = bench.catalog()
    keys = dict(zip(mapping.smiles, mapping.scorer_key))
    def key(s):
        if s not in keys:
            keys[s] = metric_key_cached(s)
        return keys[s]
    observations = {mid: evidence(ss, by_mid.get(mid), key) for mid, ss in candidates.items()}
    truth = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    def score(params):
        rows = []
        for mid, ss in candidates.items():
            wanted = truth.at[mid, 'metric_identity']
            order = apply(ss, *observations[mid], **params)
            rank = lambda seq: next((i for i, s in enumerate(seq, 1) if key(s) == wanted), 0)
            rows.append((mid, truth.at[mid, 'source'], rank(ss), rank(order), order != ss))
        df = pd.DataFrame(rows, columns=['molecule_id', 'source', 'anchor', 'proposed', 'changed']).set_index('molecule_id')
        return df, bench.validation.summarize(df.anchor, df.proposed, df.changed)
    if action == 'calibrate':
        trials = []
        for lock, boost in [(0, 0), (0, 4), (1, 4), (1, 7)]:
            for tail in (False, True):
                pars = dict(lock=lock, boost=boost, tail=tail)
                _, report = score(pars)
                trials.append(dict(params=pars, result=report))
        best = max(trials, key=lambda t: (t['result']['delta'], -t['result']['changed']))
        (OUT / 'placement_policy.json').write_text(json.dumps({'selected':best, 'trials':trials}, indent=2) + '\n')
        print(json.dumps(best), flush=True)
    else:
        params = json.loads((OUT / 'placement_policy.json').read_text())['selected']['params']
        rows, result = score(params)
        saved = pd.read_csv(shadow / 'shadow_query_ranks.csv').set_index('molecule_id')
        if not rows.anchor.sort_index().equals(saved.anchor_rank.sort_index()):
            raise RuntimeError('Cannot reproduce Kaggle starting ranks')
        report = {'all': result}
        for source, frame in rows.groupby('source'):
            report[source] = bench.validation.summarize(frame.anchor, frame.proposed, frame.changed)
        rows.to_csv(OUT / f'{name}_placement_ranks.csv')
        (OUT / f'{name}_placement.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['calibrate', 'confirm'])
    parser.add_argument('--shadow', type=Path, default=bench.SHADOW)
    parser.add_argument('--name', default='shadow495')
    args = parser.parse_args()
    run(args.action, args.shadow, args.name)
