"""Compare collision-energy-stratified reference banks with the single-scan analogue search."""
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
from casmi.spectral_edits import propose, targeted_search

bench = import_module('45_validate_analogue_neighbors')
challenge = import_module('49_challenge_spectral_edits')
OUT = ROOT/'analog_research/energy_references'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',choices=['external','screening'])
    parser.add_argument('--archived',action='store_true')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    catalog = pd.read_parquet(bench.CATALOG,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
    known_labels = pd.read_csv(bench.OUT/'evaluation_labels.csv').set_index('molecule_id')
    blocked = set(known_labels.identity_group)
    blocked |= set(pd.read_csv(challenge.DEST/'paired_ranks.csv',usecols=['group']).group)
    if args.archived:
        _,a = bench.inputs()
        _,b = bench.inputs(bench.SHADOW)
        query = pd.concat([a,b],ignore_index=True)
        truth = known_labels.rename(columns={'metric_identity':'truth'})
        original = pd.read_csv(ROOT/'analog_research/targeted_edits/shadow495_ranks.csv').set_index('molecule_id')
        original['real'] = original.generated_rank.where(original.generated_rank<=25,0)
    else:
        query, truth = challenge.make_queries(catalog,blocked)
        truth = truth.set_index('molecule_id')
        original = pd.read_csv(challenge.DEST/'paired_ranks.csv').set_index('molecule_id')
        if not truth.group.equals(original.group):
            raise ValueError('The paired challenge changed its reference identities')
        blocked |= set(truth.group)
    tag_name = args.bank + ('_archived' if args.archived else '')
    pairs, placebo = targeted_search(bench.TRAIN,catalog,query,blocked,with_control=True,
                                     energy_strata=True,include_screen=args.bank=='screening')
    known = dict(zip(catalog.smiles,catalog.scorer_key))
    cached = ROOT/'analog_research/forward_edits/prospective_scores.parquet'
    if cached.exists():
        keys = pd.read_parquet(cached,columns=['smiles','key']).drop_duplicates('smiles')
        known.update(zip(keys.smiles,keys.key))
    frame = truth[['source']].copy()
    frame['incumbent']=original.real
    for tag, matches in [('real',pairs),('control',placebo)]:
        result = propose(query,matches,catalog)
        for s in result.smiles.unique():
            if s not in known:
                known[s] = metric_key_cached(s)
        result['key'] = result.smiles.map(known)
        result = result.dropna(subset=['key']).drop_duplicates(['molecule_id','key'])
        result['rank'] = result.groupby('molecule_id').cumcount()+1
        result.to_parquet(OUT/f'{tag_name}_{tag}_proposals.parquet',index=False)
        true = result.loc[result.key.eq(result.molecule_id.map(truth.truth)) & result['rank'].le(25)]
        frame[tag]=true.set_index('molecule_id')['rank'].reindex(frame.index,fill_value=0)
    report = {}
    for source, scores in frame.groupby('source'):
        summary = bench.validation.summarize(scores.incumbent,scores.real,scores.incumbent.ne(scores.real))
        summary.update(added=int((scores.incumbent.eq(0)&scores.real.gt(0)).sum()),
                       lost=int((scores.incumbent.gt(0)&scores.real.eq(0)).sum()),
                       placebo_mrr=float((1/scores.control.where(scores.control>0,float('inf'))).mean()))
        report[source]=summary
    frame.to_csv(OUT/f'{tag_name}_ranks.csv')
    (OUT/f'{tag_name}_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
