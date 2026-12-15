"""Measure the incremental coverage and ranking value of CC0 GNPS spectra on paired replays."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import reference_strength
from casmi.reference_consensus import scan_library
from casmi.scoring_identity import connectivity

catalog=import_module('86_validate_mass_catalog')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,default=ROOT/'analog_research/gnps_reference/gnps_cc0_trainschema.parquet')
    parser.add_argument('--out',type=Path,default=ROOT/'analog_research/gnps_replay')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    report={}
    for name,folder,query,anchor in catalog.panels():
        truth=catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN,query)
        base=pd.read_csv(folder/'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
        pairs,stats=scan_library(args.library,query,exclude_copies=True,source_label='GNPS CC0')
        scores=reference_strength(pairs).sort_values(['reference','smiles'],ascending=[False,True])
        scores.to_parquet(args.out/f'{name}_reference.parquet',index=False)
        by_mid={}
        for mid,rows in scores.groupby('molecule_id',sort=False):
            group=rows.copy()
            group['metric_key']=group.smiles.map(connectivity)
            by_mid[mid]=group.dropna(subset=['metric_key']).drop_duplicates('metric_key')
        coverage=sum(connectivity(truth[mid]) in set(group.metric_key) for mid,group in by_mid.items())
        results={'query_molecules':len(anchor),'with_hits':len(by_mid),'correct_candidate_retrieved':coverage,'search':stats}
        for slot in (1,2):
            output=dict(anchor)
            calls=0
            for mid,group in by_mid.items():
                if group.empty:
                    continue
                first=group.iloc[0]
                rival=group.reference.iat[1] if len(group)>1 else 0.
                if first.reference<4.25 or first.reference-rival<.8:
                    continue
                calls+=1
                guesses=anchor[mid]
                if any(connectivity(s)==first.metric_key for s in guesses[:slot]):
                    continue
                remaining=[s for s in guesses if connectivity(s)!=first.metric_key]
                remaining.insert(slot-1,first.smiles)
                output[mid]=remaining[:25]
            ranks,perf=catalog.measure(anchor,base,output,truth)
            perf['qualified']=calls
            results[f'rank{slot}']=perf
            ranks.rename('rank').to_csv(args.out/f'{name}_r{slot}.csv')
        report[name]=results
        (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        print(name,coverage,[(results[key]['qualified'],results[key]['wins'],results[key]['losses'],results[key]['delta'])
                            for key in ('rank1','rank2')],flush=True)


if __name__=='__main__':
    main()
