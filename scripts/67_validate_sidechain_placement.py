"""Measure whether side chains can recover candidates displaced by the virtual-product stage."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity, scored_rank
from casmi.rank_recovery import move_main_first, restore_supported

bench=import_module('45_validate_analogue_neighbors')
early=import_module('55_test_early_edit_placement')
scans=import_module('59_verify_rank_compaction')
RESEARCH=ROOT/'analog_research'
SHADOW=ROOT/'anchor_control_results/shadow509'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--independent',action='store_true')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out=RESEARCH/'sidechain_placement'
    out.mkdir(exist_ok=True)
    calibration=pd.read_parquet(RESEARCH/'sidechain/forward_candidates.parquet')
    calibration['score']=calibration.forward
    positives=pd.read_csv(RESEARCH/'sidechain/forward_ranks.csv').set_index('molecule_id').forward
    model,threshold,folds=early.fit(calibration,positives,out)
    if args.independent:
        shadow=ROOT/'anchor_control_results/shadow509_independent'
        proposals=calibration.sort_values(['molecule_id','score','smiles'],ascending=[True,False,True])
    else:
        shadow=SHADOW
        proposals=pd.read_parquet(RESEARCH/'sidechain_shadow/true_spectrum_sidechain_proposals.parquet')
    groups=dict(tuple(proposals.groupby('molecule_id',sort=False)))
    labels=scans.resolve_smiles(bench.TRAIN,pd.read_parquet(shadow/'effective_query_spectra.parquet'))
    before=shadow/('submission_before_vt.csv' if args.independent else 'layers/submission_before_vt.csv')
    prev=pd.read_csv(before,dtype=str).set_index('molecule_id').smiles.str.split(';')
    final=pd.read_csv(shadow/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';')
    baseline=pd.read_csv(shadow/'shadow_query_ranks.csv').set_index('molecule_id')
    stage=pd.read_parquet(shadow/'frozen_candidate_evidence.parquet',
                          columns=['molecule_id','smiles','main_rank'])
    main_leaders=stage.loc[stage.main_rank.eq(1)].groupby('molecule_id').smiles.agg(set).to_dict()
    signals=early.observations(proposals,final.index)
    present=signals.smiles.notna()
    confidence=pd.Series(0.,index=final.index)
    if args.independent:
        confidence=pd.read_csv(out/'oof_confidence.csv').set_index('molecule_id').probability.reindex(final.index)
    else:
        confidence.loc[present]=model.predict_proba(signals.loc[present,early.FIELDS])[:,1]
    rows=[]
    for mid,anchor in final.items():
        challenger=signals.at[mid,'smiles'] if present[mid] else None
        new_keys=[connectivity(s) for s in anchor]
        head=connectivity(challenger) if challenger else None
        recover,used=restore_supported(anchor,prev[mid],challenger)
        joined,lead_moved=move_main_first(anchor,prev[mid],main_leaders.get(mid))
        if not lead_moved:
            joined=recover
        insert=list(recover)
        admitted = bool(head and head not in new_keys and threshold is not None and confidence[mid]>=threshold)
        if admitted:
            insert.insert(1,challenger)
            insert=insert[:25]
        tails=list(recover)
        if mid in groups:
            extras=[]
            seen=set(new_keys)
            for candidate in groups[mid].itertuples(index=False):
                if candidate.score < .36 or len(extras)==2:
                    break
                key=connectivity(candidate.smiles)
                if key and key not in seen:
                    extras.append(candidate.smiles)
                    seen.add(key)
            if extras:
                tails=tails[:25-len(extras)]+extras
        actual=scored_rank(anchor,labels[mid])
        if actual!=baseline.at[mid,'anchor_rank']:
            raise ValueError('Starting rank disagrees with the scored pipeline')
        rows.append((mid,actual,scored_rank(recover,labels[mid]),scored_rank(insert,labels[mid]),
                     scored_rank(joined,labels[mid]),lead_moved or used,
                     scored_rank(tails,labels[mid]),used,admitted,tails!=anchor,confidence[mid]))
    ranks=pd.DataFrame(rows,columns=['molecule_id','anchor','restore','early','combined','combined_changed',
                                    'tail','restored','admitted','tail_changed','confidence'])
    ranks['source']=ranks.molecule_id.map(baseline.source)
    report={'gating':{'threshold':threshold,'development_folds':folds}}
    for name,changes in [('restore',ranks.restored),('early',ranks.restored|ranks.admitted),('tail',ranks.tail_changed),
                         ('combined',ranks.combined_changed)]:
        report[name]=bench.validation.summarize(ranks.anchor,ranks[name],changes)
    report['by_source']={src:bench.validation.summarize(f.anchor,f.restore,f.restored) for src,f in ranks.groupby('source')}
    name='shadow509_independent' if args.independent else 'shadow509'
    ranks.to_csv(out/f'{name}_ranks.csv',index=False)
    (out/f'{name}_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
