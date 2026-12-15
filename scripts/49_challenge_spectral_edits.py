"""Prospective standalone generation test on new assay molecules with a precursor-matched spectrum control."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.assay_panel import sample_assays
from casmi.chemistry import metric_key_cached
from casmi.spectral_edits import propose, targeted_search

bench = import_module('45_validate_analogue_neighbors')
DEST = ROOT / 'analog_research/prospective_edits'


def make_queries(mapping, blocked):
    return sample_assays(bench.TRAIN,mapping,blocked)


def main():
    RDLogger.DisableLog('rdApp.*')
    DEST.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_parquet(bench.CATALOG, columns=['identity_group', 'inchikey14', 'scorer_key', 'smiles', 'libs', 'mono_mass'])
    blocked = set(pd.read_csv(bench.OUT / 'evaluation_labels.csv').identity_group)
    query, truth = make_queries(mapping, blocked)
    if blocked & set(truth.group) or not truth.group.is_unique:
        raise ValueError('Prospective panel includes a previous molecule')
    hits, placebo = targeted_search(bench.TRAIN, mapping, query, blocked | set(truth.group), with_control=True)
    truth = truth.set_index('molecule_id')
    keys = dict(zip(mapping.smiles, mapping.scorer_key))
    for name, pairs in [('real', hits), ('control', placebo)]:
        model = propose(query, pairs, mapping)
        model.to_parquet(DEST / f'{name}_candidates.parquet', index=False)
        ranks = {}
        for mid, frame in model.groupby('molecule_id', sort=False):
            distinct = set()
            for s in frame.smiles:
                if s not in keys:
                    keys[s] = metric_key_cached(s)
                key = keys[s]
                if not key or key in distinct:
                    continue
                distinct.add(key)
                if key == truth.at[mid, 'truth']:
                    ranks[mid] = len(distinct)
                    break
                if len(distinct) == 25:
                    break
        truth[name] = pd.Series(ranks).reindex(truth.index).fillna(0).astype(int)
    report = {}
    for source, frame in truth.groupby('source'):
        result = bench.validation.summarize(frame.control, frame.real, frame.real.ne(frame.control))
        result.update(real_top25=int(frame.real.gt(0).sum()), control_top25=int(frame.control.gt(0).sum()),
                      real_top1=int(frame.real.eq(1).sum()), control_top1=int(frame.control.eq(1).sum()))
        report[source] = result
    truth.drop(columns=['truth']).to_csv(DEST / 'paired_ranks.csv')
    (DEST / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
