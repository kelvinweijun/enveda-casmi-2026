"""Measure whether mass-consistent analogue edits recover identities missing from the ranked lists."""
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
from casmi.chemistry import metric_key_cached
from casmi.spectral_edits import propose, targeted_search

bench = import_module('45_validate_analogue_neighbors')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'analog_research/edits')
    parser.add_argument('--shadow', type=Path, default=bench.SHADOW)
    parser.add_argument('--name', default='shadow495')
    parser.add_argument('--targeted', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    arch, q1 = bench.inputs()
    held, q2 = bench.inputs(args.shadow)
    query = pd.concat([q1, q2], ignore_index=True)
    table = pd.read_parquet(bench.CATALOG, columns=['identity_group', 'inchikey14', 'smiles', 'scorer_key', 'mono_mass'])
    if args.targeted:
        cached = args.out / 'edit_window_hits.parquet'
        if cached.is_file():
            hits = pd.read_parquet(cached)
            if not set(hits.spectrum_id).issubset(set(query.spectrum_id)):
                raise ValueError('Cached edit references belong to a different query set')
        else:
            withheld = pd.read_csv(bench.OUT / 'evaluation_labels.csv', usecols=['identity_group'])
            hits = targeted_search(bench.TRAIN, table, query, set(withheld.identity_group))
            hits.to_parquet(cached, index=False)
    else:
        hits = pd.read_parquet(bench.OUT / 'analogue_hits.parquet')
    model = propose(query, hits, table)
    model.to_parquet(args.out / 'generated.parquet', index=False)
    # Resolve scorer identities and access the answer key only after final candidate ordering.
    keys = dict(zip(table.smiles, table.scorer_key))
    def key(s):
        if s not in keys:
            keys[s] = metric_key_cached(s)
        return keys[s]
    model['key'] = [key(s) for s in model.smiles]
    model = model.dropna(subset=['key']).drop_duplicates(['molecule_id', 'key'])
    truth = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    lists = {**arch, **held}
    rows = []
    for mid, target in truth.iterrows():
        generated = list(model.loc[model.molecule_id.eq(mid), 'key'])
        anchor = [key(s) for s in lists[mid]]
        new = [k for k in generated if k not in anchor]
        identity = target.metric_identity
        rank = lambda seq: seq.index(identity) + 1 if identity in seq else 0
        rows.append((mid, target.source, len(generated), rank(generated), len(new), rank(anchor), rank(new)))
    rows = pd.DataFrame(rows, columns=['molecule_id', 'source', 'generated', 'generated_rank', 'new_candidates',
                                      'anchor_rank', 'new_rank'])
    rows.to_csv(args.out / f'{args.name}_ranks.csv', index=False)
    report = {}
    for source, part in rows.groupby('source'):
        report[source] = dict(molecules=len(part), generated_for=int(part.generated.gt(0).sum()),
                              recovered_any=int(part.generated_rank.gt(0).sum()),
                              recovered_top25=int(part.generated_rank.between(1, 25).sum()),
                              standalone_mrr25=float(np.mean([1 / r if 0 < r <= 25 else 0 for r in part.generated_rank])),
                              anchor_misses=int(part.anchor_rank.eq(0).sum()),
                              new_hits_any=int(part.new_rank.gt(0).sum()),
                              new_hits_top25=int(part.new_rank.between(1, 25).sum()))
    (args.out / f'{args.name}_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
