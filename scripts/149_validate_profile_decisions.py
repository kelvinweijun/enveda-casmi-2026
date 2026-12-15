"""Test near-head reference corrections, reversed energies, and missing correct references."""
from importlib import import_module
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem,RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity,scored_rank

match = import_module('143_validate_fragment_profiles')
OUT = match.OUT


def pick(ranked,arm):
    if not len(ranked):
        return None
    first = ranked.iloc[0]
    margin = first.vote - (ranked.vote.iat[1] if len(ranked)>1 else 0.)
    if first.pooled < .65 or first.shared < 5 or margin < .08:
        return None
    if arm!='pooled':
        other = 'reverse' if arm=='ordered' else 'ordered'
        if first[arm] < .55 or first[arm]-first[other]<.06:
            return None
    return first.identity


def near(order,key):
    if key is None or key not in order[1:3] or order[0]==key:
        return list(order)
    pos = order.index(key)
    return [order[pos], *order[:pos], *order[pos+1:]]


def evaluate(name,truth,anchors,strengths,evidence):
    by_id = dict(tuple(evidence.groupby('molecule_id',sort=False)))
    records = []
    for mid,smiles in truth.items():
        answer = connectivity(smiles)
        parent = anchors[mid]
        base = scored_rank(parent,smiles)
        row = dict(molecule_id=mid,parent=base)
        paired = by_id.get(mid)
        for stress in ('present','excluded'):
            use = paired
            if stress=='excluded' and paired is not None:
                use = paired.loc[paired.identity.ne(answer)]
            active = strengths.get(mid,0.)<.825 and use is not None and len(use)>0
            scores = match.aggregate(use) if active else {}
            for arm in ('pooled','ordered','reverse'):
                chosen = pick(scores[arm],arm) if active else None
                keys = [connectivity(s) for s in parent[:3]] if chosen else []
                prefix = near(keys,chosen)
                changed = keys!=prefix
                rank = base
                if changed and base in (1,2,3):
                    rank = prefix.index(answer)+1
                row[stress+'_'+arm] = rank
                row[stress+'_'+arm+'_edit'] = changed
        records.append(row)
    table = pd.DataFrame(records).set_index('molecule_id')
    table.to_parquet(OUT/(name+'_near.parquet'))
    result={}
    for stress in ('present','excluded'):
        for arm in ('pooled','ordered','reverse'):
            tag = stress+'_'+arm
            result[tag] = dict(match.bench.paired(table.parent,table[tag]), edits=int(table[tag+'_edit'].sum()))
    result['ordered_vs_pooled']=match.bench.paired(table.present_pooled,table.present_ordered)
    print(name,{k:(v['edits'],round(v['delta'],5),v['wins'],v['losses']) for k,v in result.items()
                if k in ('present_ordered','present_pooled','excluded_ordered')},flush=True)
    return result


def main():
    evidence=pd.read_parquet(OUT/'independent_reference_evidence.parquet')
    report={}
    for native in (False,True):
        for name,truth,anchors,strengths in match.bench.sources(native):
            report[name]=evaluate(name,truth,anchors,strengths,evidence)
    worker = pd.read_parquet(ROOT/'analog_research/calibrated_pubchem_channel/ranks.parquet').set_index(['scenario','molecule_id'])
    fold = pd.read_parquet(ROOT/'analog_research/pubchem_consensus/fold_safe/ranks.parquet')
    answers = pd.read_parquet(ROOT/'analog_research/catalogue_engine_replay/confirmed.parquet').answer
    crosswalk={}
    for name in ('development','independent'):
        ranks=pd.read_parquet(OUT/(name+'_near.parquet'))
        for mid in ranks.loc[ranks.parent.ne(ranks.present_ordered)].index:
            s=answers.at[mid]
            for candidate in {connectivity(s),Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]}:
                ix=('reference_in_other_libraries',candidate)
                if ix in worker.index:
                    crosswalk[mid]=dict(original=int(ranks.at[mid,'parent']),ordered=int(ranks.at[mid,'present_ordered']),
                        worker_ab=int(worker.at[ix,'control_control']),worker_fold0=int(fold.at[ix,'raw']))
                    break
    report['native_worker_crosswalk']=crosswalk
    (OUT/'near_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
