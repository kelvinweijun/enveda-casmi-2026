"""Replay the forward-ranked generator with and without the true identity in the incumbent shortlist."""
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
from casmi.edit_placement import apply, apply_fused, early_probability, evidence, fused_proposals

bench = import_module('45_validate_analogue_neighbors')
early = import_module('55_test_early_edit_placement')
OUT = ROOT / 'analog_research/fused_submission'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=ROOT/'analog_research/forward_edits')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--fit-only',action='store_true',
                        help='Fit scaffold-grouped placement confidence before the paired replay is ready')
    parser.add_argument('--additions-only',action='store_true',
                        help='Reserve expanded-reference evidence for candidates absent from the parent list')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out = args.out
    out.mkdir(exist_ok=True)
    d = args.scores
    def load_mixed(name):
        scored = pd.read_parquet(d / f'{name}_scores.parquet')
        original = scored[['molecule_id','smiles','score','supporting_parents','edit']]
        return original, fused_proposals(original,scored), dict(zip(scored.smiles,scored.key))
    _, training, _ = load_mixed('prospective')
    ranks = pd.read_csv(d / 'prospective_ranks.csv').set_index('molecule_id').real_blend
    fitted, _, _ = early.fit(training, ranks, out)
    calibration = json.loads((out / 'calibration.json').read_text())
    train_x = early.observations(training,ranks.index).dropna(subset=['smiles'])
    cached = {mid:early_probability(frame,calibration) for mid,frame in training.groupby('molecule_id')}
    if not np.allclose(fitted.predict_proba(train_x[early.FIELDS])[:,1],train_x.index.map(cached),atol=1e-8):
        raise ValueError('Deployment confidence differs from the fitted model')
    if args.fit_only:
        print(json.dumps({'threshold':calibration['threshold'],'oof':calibration['oof']}),flush=True)
        return
    archive,_ = bench.inputs()
    shadow = ROOT / 'anchor_control_results/shadow509'
    held,_ = bench.inputs(shadow)
    lists = {**archive,**held}
    orig, mix, cached_keys = load_mixed('archive_and_shadow')
    originals = dict(tuple(orig.groupby('molecule_id',sort=False)))
    mixed = dict(tuple(mix.groupby('molecule_id',sort=False)))
    catalog = bench.catalog()
    known = dict(zip(catalog.smiles,catalog.scorer_key))
    known.update(cached_keys)
    def key(s):
        if s not in known:
            known[s] = metric_key_cached(s)
        return known[s]
    truth = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    policy = json.loads((ROOT/'analog_research/targeted_edits/placement_policy.json').read_text())['selected']['params']
    if args.additions_only:
        policy['boost']=0
    rows = []
    for mid, t in truth.iterrows():
        anchor = lists[mid]
        original = originals.get(mid)
        ordered = mixed.get(mid)
        rank = lambda items: next((i for i,s in enumerate(items,1) if key(s) == t.metric_identity),0)
        result, used = apply_fused(anchor,original,ordered,calibration,**policy,key=key)
        if result[0] != anchor[0] or len(result) > 25:
            raise ValueError('Production rank contract failed in replay')
        first = apply(anchor,*evidence(anchor,original,key),**policy)
        removed = [s for s in anchor if key(s) != t.metric_identity]
        missing, used_missing = apply_fused(removed,original,ordered,calibration,**policy,key=key)
        plain_missing = apply(removed,*evidence(removed,original,key),**policy)
        rows.append((mid,t.source,rank(anchor),rank(first),rank(result),rank(plain_missing),rank(missing),
                     used,used_missing,result!=anchor,result!=first))
    table = pd.DataFrame(rows,columns=['molecule_id','source','anchor','conservative','fused','absent_conservative',
                    'absent_fused','early','early_after_removal','changed','changed_vs_conservative']).set_index('molecule_id')
    saved = pd.read_csv(shadow/'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
    if not table.loc[saved.index,'anchor'].equals(saved):
        raise RuntimeError('Official pipeline ranks did not reproduce')
    report = {}
    for src, part in table.groupby('source'):
        report[src] = dict(actual=bench.validation.summarize(part.anchor,part.fused,part.changed),
            vs_first=bench.validation.summarize(part.conservative,part.fused,part.changed_vs_conservative),
            absent=bench.validation.summarize(part.absent_conservative,part.absent_fused,
                                              part.absent_conservative.ne(part.absent_fused)),
            early=int(part.early.sum()),early_after_removal=int(part.early_after_removal.sum()))
    suffix = '_additions_only' if args.additions_only else ''
    table.to_csv(out/f'paired_ranks{suffix}.csv')
    (out/f'report{suffix}.json').write_text(json.dumps(report,indent=2)+'\n')
    for src,r in report.items():
        print(src,r['actual']['delta'],r['vs_first']['delta'],r['absent']['delta'],r['early'], flush=True)


if __name__ == '__main__':
    main()
