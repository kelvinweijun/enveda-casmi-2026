"""Measure full-list gains from independently generated candidates on the 144-molecule pipeline replay."""
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.edit_placement import apply, apply_fused, evidence, fused_proposals
from casmi.scoring_identity import connectivity, scored_rank

bench = import_module('45_validate_analogue_neighbors')
challenge = import_module('49_challenge_spectral_edits')
rank_validation = import_module('59_verify_rank_compaction')
RESEARCH = ROOT/'analog_research'
SHADOW = ROOT/'anchor_control_results/shadow509_independent'


def spectrum_signatures(query):
    fields = ['adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev','instrument_type']
    return {mid:Counter((a,m,tuple(f),tuple(i),tuple(energy) if energy is not None else (),instrument)
                        for a,m,f,i,energy,instrument in rows[fields].itertuples(index=False,name=None))
            for mid,rows in query.groupby('molecule_id')}


def arm(name):
    expanded = name.startswith('expanded')
    scores = RESEARCH/('screening_forward_edits' if expanded else 'forward_edits')
    placement = RESEARCH/('screening_fused_submission' if expanded else 'fused_submission')
    values = pd.read_parquet(scores/'prospective_scores.parquet')
    original = values[['molecule_id','smiles','score','supporting_parents','edit']]
    mixed = fused_proposals(original,values)
    calibration = json.loads((placement/'calibration.json').read_text())
    oof = pd.read_csv(placement/'oof_confidence.csv').set_index('molecule_id').probability
    return dict(tuple(original.groupby('molecule_id'))),dict(tuple(mixed.groupby('molecule_id'))),calibration,oof


def main():
    RDLogger.DisableLog('rdApp.*')
    query = pd.read_parquet(SHADOW/'effective_query_spectra.parquet')
    anchors = pd.read_csv(SHADOW/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';')
    catalog = pd.read_parquet(bench.CATALOG,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
    blocked = set(pd.read_csv(bench.OUT/'evaluation_labels.csv').identity_group)
    prior, labels = challenge.make_queries(catalog,blocked)
    if spectrum_signatures(query)!=spectrum_signatures(prior):
        raise ValueError('The original generator and 0.509 simulations scored different observations')
    labels = labels.set_index('molecule_id')
    truth = rank_validation.resolve_smiles(bench.TRAIN,query)
    official = pd.read_csv(SHADOW/'shadow_query_ranks.csv').set_index('molecule_id')
    summary = official[['source','anchor_rank']].copy()
    summary['anchor'] = pd.Series({m:scored_rank(v,truth[m]) for m,v in anchors.items()},dtype='int64')
    policy = json.loads((RESEARCH/'targeted_edits/placement_policy.json').read_text())['selected']['params']
    unconditioned = pd.read_parquet(RESEARCH/'prospective_edits/real_candidates.parquet')
    groups = dict(tuple(unconditioned.groupby('molecule_id')))
    summary['original']=[scored_rank(apply(anchors[m],*evidence(anchors[m],groups.get(m)),**policy),truth[m])
                         for m in summary.index]
    for name in ('forward','expanded','expanded_additions'):
        old,mixed,calibration,confidence = arm(name)
        params = dict(policy)
        if name=='expanded_additions':
            params['boost']=0
        attempted, proposed = {},{}
        if set(confidence.index)!=set(truth):
            raise RuntimeError('Missing out-of-fold confidence for a query')
        for mid in summary.index:
            answer, attempted[mid] = apply_fused(anchors[mid],old.get(mid),mixed.get(mid),calibration,**params,
                                                validation_probability=float(confidence.at[mid]))
            proposed[mid] = scored_rank(answer,truth[mid])
        summary[name] = pd.Series(proposed,dtype='int64')
        summary[f'{name}_promotions'] = pd.Series(attempted)
    report = {}
    for source, frame in [('all',summary),*summary.groupby('source')]:
        methods=('original','forward','expanded','expanded_additions')
        report[source]={name:bench.validation.summarize(frame.anchor,frame[name],frame.anchor.ne(frame[name]))
                        for name in methods}
        report[source]['coverage']={name:int((frame.anchor.eq(0)&frame[name].gt(0)).sum()) for name in methods}
    report['scorer_validation'] = dict(old_rank_disagreements=int(summary.anchor.ne(summary.anchor_rank).sum()),
                                       old_truth_disagreements=sum(connectivity(truth[m])!=labels.at[m,'truth']
                                                                   for m in truth))
    summary.to_csv(SHADOW/'paired_generation_ranks.csv')
    (SHADOW/'paired_generation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
