"""Measure exact additional identity recovery from fragment-supported consecutive edits."""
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
from casmi.sequential_edits import choose_paths, propose
from casmi.spectral_edits import PATTERNS, targeted_search

bench = import_module('45_validate_analogue_neighbors')
challenge = import_module('49_challenge_spectral_edits')
OUT = ROOT / 'analog_research/two_step_edits'


def main():
    OUT.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    old = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    catalog = pd.read_parquet(bench.CATALOG, columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
    q, labels = challenge.make_queries(catalog,set(old.identity_group))
    labels = labels.set_index('molecule_id')
    if len(labels) != 144 or set(labels.group) & set(old.identity_group):
        raise ValueError('The independent generation panel changed')
    blocked = set(labels.group) | set(old.identity_group)
    paths = choose_paths(q)
    windows = {mid: sorted({PATTERNS[i][1]+PATTERNS[j][1] for i,j in pairs}) for mid,pairs in paths.items()}
    real, control = targeted_search(bench.TRAIN,catalog,q,blocked,with_control=True,deltas_by_molecule=windows)
    single = pd.read_parquet(challenge.DEST/'real_candidates.parquet')
    known = dict(zip(catalog.smiles,catalog.scorer_key))
    def add_key(frame):
        for s in frame.smiles.unique():
            if s not in known:
                known[s] = metric_key_cached(s)
        frame['key'] = frame.smiles.map(known)
        return frame.dropna(subset=['key']).drop_duplicates(['molecule_id','key'])
    single = add_key(single)
    past = {mid:set(s.key) for mid,s in single.groupby('molecule_id')}
    results = labels[['source']].copy()
    for name, arm in [('real',real),('control',control)]:
        result = add_key(propose(q,arm,catalog,paths))
        result.to_parquet(OUT/f'{name}_hypotheses.parquet',index=False)
        new = np.fromiter((k not in past.get(m, ()) for m,k in zip(result.molecule_id,result.key)),
                          dtype=bool,count=len(result))
        ranks = result.assign(rank=result.groupby('molecule_id').cumcount()+1)
        additional = result.loc[new].copy()
        additional['rank'] = additional.groupby('molecule_id').cumcount()+1
        for suffix, frame in [('',ranks),('_new',additional)]:
            correct = frame.loc[frame.key.eq(frame.molecule_id.map(labels.truth)) & frame['rank'].le(25)]
            results[name+suffix] = correct.set_index('molecule_id')['rank'].reindex(results.index,fill_value=0)
    report = {}
    for src, part in results.groupby('source'):
        d = bench.validation.summarize(part.control,part.real,part.control.ne(part.real))
        d.update(with_intermediate=int(part.index.isin(paths).sum()),real_recall=int(part.real.gt(0).sum()),
                 control_recall=int(part.control.gt(0).sum()),real_additional=int(part.real_new.gt(0).sum()),
                 control_additional=int(part.control_new.gt(0).sum()))
        report[src]=d
    results.to_csv(OUT/'paired_ranks.csv')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
