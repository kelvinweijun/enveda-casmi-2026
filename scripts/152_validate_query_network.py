"""Compare molecular-network evidence against a mass-matched rewiring of the same graph."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.query_network import links,neighborhood,rerank
from casmi.scoring_identity import scored_rank

bench=import_module('125_validate_analogue_fusion')
DATA=ROOT/'analog_research'
OUT=DATA/'query_network'


def evaluate(name,q,truth,anchors,strengths,matcher,free_shift,destination):
    edges,masses=links(q,matcher.top_peaks,matcher.modcos,free_shift=free_shift)
    edges.to_parquet(destination/(name+'_edges.parquet'),index=False)
    linked=len(set(edges.a)|set(edges.b))
    stats=dict(molecules=q.molecule_id.nunique(),edges=len(edges),connected=linked,
               replicated=int(edges.replicate.ge(.65).sum()))
    if truth is None:
        return stats
    records=[]
    for mid,ans in truth.items():
        parent=anchors[mid]
        base=scored_rank(parent,ans)
        row=dict(molecule_id=mid,parent=base)
        for tag,ctrl in [('measured',False),('rewired',True)]:
            neighbors=neighborhood(mid,edges,masses,ctrl)
            tail,head=rerank(mid,anchors,strengths,neighbors)
            for name_,order in [('tail',tail),('head',head)]:
                if sorted(order)!=sorted(parent) or (name_=='tail' and order[:1]!=parent[:1]):
                    raise ValueError('Batch networking changed the candidate set or a protected guess')
                key=tag+'_'+name_
                row[key]=scored_rank(order,ans) if parent!=order else base
                row[key+'_edits']=order!=parent
        records.append(row)
    table=pd.DataFrame(records).set_index('molecule_id')
    for key in ('measured_tail','measured_head','rewired_tail','rewired_head'):
        stats[key]=dict(bench.paired(table.parent,table[key]),edits=int(table[key+'_edits'].sum()))
    stats['measured_vs_rewired']=bench.paired(table.rewired_head,table.measured_head)
    table.to_parquet(destination/(name+'_ranks.parquet'))
    return stats


def main(free_shift):
    destination=OUT/'free_shift' if free_shift else OUT
    destination.mkdir(exist_ok=True,parents=True)
    matcher,_=bench.retrieval.public_modules()
    report={}
    q=pd.read_parquet(ROOT/'tools/_compdl/test.parquet')
    report['visible_graph']=evaluate('visible',q,None,None,None,matcher,free_shift,destination)
    print('visible',report['visible_graph'],flush=True)
    for native in (False,True):
        q,_=bench.retrieval.panels(native)
        for name,truth,anchors,strengths in bench.sources(native):
            r=evaluate(name,q.loc[q.molecule_id.isin(truth.index)],truth,anchors,strengths,matcher,free_shift,destination)
            report[name]=r
            print(name,r['edges'],r['connected'],round(r['measured_head']['delta'],5),
                  round(r['measured_vs_rewired']['delta'],5),flush=True)
    path=DATA/'prospective_natural_products'
    q=pd.read_parquet(path/'queries.parquet')
    from_disk=json.loads((path/'anchors.json').read_bytes())
    report['prospective']=evaluate('prospective',q,pd.read_parquet(path/'truth.parquet').normalized_smiles,
        {m:r.get('observed',[]) for m,r in from_disk.items()}, {},matcher,free_shift,destination)
    (destination/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--free-shift',action='store_true')
    RDLogger.DisableLog('rdApp.*')
    main(cli.parse_args().free_shift)
