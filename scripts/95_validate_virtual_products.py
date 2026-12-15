"""Test query-conditioned derivatives of documented natural products against untouched scored lists."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import natural_catalog, raw_key
from casmi.mass_catalog import append_proposals
from casmi.scoring_identity import scored_rank
from casmi.virtual_products import order_products, virtual_candidates

catalog = import_module('86_validate_mass_catalog')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel',choices=['archive','development','independent'],action='append')
    cli.add_argument('--scored',type=Path,help='Use candidate scores exported by the private validation notebook')
    args=cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    root=ROOT/'analog_research'
    out=root/'virtual_product_replay'
    out.mkdir(exist_ok=True)
    weights=root/'fragment_difference_fit/with_differences.npz'
    natural=natural_catalog(next((root/'coconut_reference').glob('*.csv')),root/'catalogue_engine_replay/documentation.npz')
    natural_keys=set(natural.inchikey14.dropna())
    for name,folder,query,anchor in catalog.panels():
        if args.panel and name not in args.panel:
            continue
        truth=catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN,query)
        baseline=pd.read_csv(folder/'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
        if args.scored:
            ordered=pd.read_parquet(args.scored/f'{name}_products.parquet')
            if not set(ordered.molecule_id)<=set(anchor):
                raise ValueError('Candidate scores belong to a different panel')
        else:
            candidates=virtual_candidates(query,natural,weights,control=True)
            ordered=order_products(query,candidates,weights)
            ordered.to_parquet(out/f'{name}_products.parquet',index=False)
        report={}
        for channel, group in ordered.groupby('channel'):
            lists={mid:r.smiles.tolist() for mid,r in group.groupby('molecule_id',sort=False)}
            ranks=pd.Series({mid:scored_rank(lists.get(mid,[])[:25],s) for mid,s in truth.items()})
            absent=pd.Series({mid:raw_key(s) not in natural_keys for mid,s in truth.items()})
            new=append_proposals(anchor,group,slots=3)
            _,perf=catalog.measure(anchor,baseline,new,truth)
            report[channel]=dict(queries=len(truth),generated=len(group),covered_queries=len(lists),
                                 generated_top25=int(ranks.gt(0).sum()),correct_outside_coconut=int((absent&ranks.gt(0)).sum()),
                                 targets_outside_coconut=int(absent.sum()),correct_at_one=int(ranks.eq(1).sum()),tail=perf)
        (out/f'{name}_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        print(name,{c:(d['generated_top25'],d['correct_outside_coconut'],d['tail']['delta']) for c,d in report.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
