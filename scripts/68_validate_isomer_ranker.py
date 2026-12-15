"""Compare same-formula spectral reranking on two exact replays of the scored 0.509 pipeline."""
import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import reorder
from casmi.energy_spectrum import score_model
from casmi.forward_spectrum import score_model as score_ridge
from casmi.scoring_identity import composition, connectivity

bench = import_module('45_validate_analogue_neighbors')
indexed = import_module('59_verify_rank_compaction')
PANELS = {'development':'shadow509', 'independent':'shadow509_independent'}
MARGINS = (.025, .05, .075)


def read_panel(name):
    path = ROOT/'anchor_control_results'/PANELS[name]
    query = pd.read_parquet(path/'effective_query_spectra.parquet')
    answers = pd.read_csv(path/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';').to_dict()
    if set(answers)!=set(query.molecule_id):
        raise ValueError('Missing rows in the scored pipeline input')
    return path, query, answers


def find_matches(path, query, answers):
    truth = indexed.resolve_smiles(bench.TRAIN,query)
    known = pd.read_csv(path/'shadow_query_ranks.csv').set_index('molecule_id')
    matching = {}
    for mid, smiles in truth.items():
        key, elements = connectivity(smiles),composition(smiles)
        matching[mid]={i for i,s in enumerate(answers[mid],1)
                       if composition(s)==elements and connectivity(s)==key}
        if min(matching[mid],default=0)!=known.anchor_rank.at[mid]:
            raise ValueError('Official pipeline control ranks changed')
    return matching, known.source


def evaluate(rows, matched, source, lock, margin, column):
    records=[]
    for mid, candidates in rows.groupby('molecule_id',sort=False):
        order=reorder(candidates,column,margin,lock)
        good=matched[mid]
        position=next((r for r,i in enumerate(order,1) if i in good),0)
        records.append((mid,min(good,default=0),position,order!=list(range(1,len(order)+1))))
    ranks=pd.DataFrame(records,columns=['molecule_id','anchor','proposed','changed']).set_index('molecule_id')
    ranks['source']=source
    return ranks, bench.validation.summarize(ranks.anchor,ranks.proposed,ranks.changed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,default=ROOT/'analog_research/isomer_model')
    parser.add_argument('--direct',type=Path)
    parser.add_argument('--existing-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    out=ROOT/'analog_research/isomer_replay'
    out.mkdir(exist_ok=True)
    artifacts={
        'ridge':ROOT/'analog_research/forward480',
        'external_energy':ROOT/'analog_research/energy_model/energy_forward.pt',
    }
    if not args.existing_only:
        artifacts.update(tims_warmup=args.models/'energy_before_pairwise.pt',same_formula=args.models/'energy_forward.pt')
    if args.direct:
        artifacts['direct_matcher']=args.direct
    fitted={}
    report={}
    for name in PANELS:
        path,query,answers=read_panel(name)
        matched, source=find_matches(path,query,answers)
        report[name]={}
        for arm, checkpoint in artifacts.items():
            features=out/f'{name}_{arm}_scores.parquet'
            receipt=features.with_suffix('.json')
            files=[checkpoint/'forward_pos.npz',checkpoint/'forward_neg.npz'] if arm=='ridge' else [checkpoint]
            provenance={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (*files,path/'shadow_anchor.csv',path/'effective_query_spectra.parquet')}
            if features.exists() and receipt.exists() and json.loads(receipt.read_text())==provenance:
                evidence=pd.read_parquet(features)
            else:
                if arm=='direct_matcher':
                    from casmi.isomer_matcher import score_model as score_direct
                    evidence=score_direct(answers,query,checkpoint)
                elif arm=='ridge':
                    evidence=score_ridge(answers,query,checkpoint)
                else:
                    evidence=score_model(answers,query,checkpoint)
                evidence.to_parquet(features,index=False)
                receipt.write_text(json.dumps(provenance,indent=2)+'\n')
            if name=='development':
                trials=[]
                for lock in (0,1):
                    for margin in MARGINS:
                        _, result=evaluate(evidence,matched,source,lock,margin,'analogue')
                        _, placebo=evaluate(evidence,matched,source,lock,margin,'control')
                        trials.append((lock,margin,result,placebo))
                allowed=[v for v in trials if v[2]['changed']>=5 and v[2]['delta']>v[3]['delta'] and v[2]['delta']>0.]
                best=max(allowed or trials,key=lambda v:(v[2]['delta'],-v[2]['losses']))
                fitted[arm]=(best[0],best[1])
                report[name][arm]=dict(lock=best[0],margin=best[1],eligible_for_confirmation=bool(allowed),
                                       real=best[2],placebo=best[3])
            else:
                lock,margin=fitted[arm]
                ranks,real=evaluate(evidence,matched,source,lock,margin,'analogue')
                _,placebo=evaluate(evidence,matched,source,lock,margin,'control')
                results={src:bench.validation.summarize(f.anchor,f.proposed,f.changed) for src,f in ranks.groupby('source')}
                report[name][arm]=dict(lock=lock,margin=margin,real=real,placebo=placebo,by_source=results)
                ranks.to_csv(out/f'{name}_{arm}_ranks.csv')
            print(name,arm,report[name][arm]['real']['delta'],flush=True)
    filename='existing_report.json' if args.existing_only else 'report.json'
    (out/filename).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
