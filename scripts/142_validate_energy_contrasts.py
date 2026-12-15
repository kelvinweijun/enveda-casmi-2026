"""Test collision-energy evidence on held-out real candidate lists and against reversed energy labels."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.energy_contrasts import query_pairs,scores
from casmi.isomer_disagreement import formula
from casmi.scoring_identity import scored_rank
from casmi.structural_properties import ADDUCT

bench = import_module('125_validate_analogue_fusion')
OUT = ROOT/'analog_research/energy_contrasts'
ARMS = ('mean','ordered','reversed','energy_head')


def rerank(parent,view,models):
    orders = {k:list(parent) for k in ARMS}
    if not view or len(parent)<2:
        return orders
    n = min(12,len(parent))
    formulas = [formula(s) for s in parent[:n]]
    evidence = {}
    prior = -np.log(np.arange(1.,n+1.))
    for arm in ('mean','ordered','reversed'):
        evidence[arm] = scores(parent[:n],view,models,arm)
        priority = prior + .5 * evidence[arm]
        for f in set(formulas[1:])-{None,''}:
            positions = [i for i in range(1,n) if formulas[i]==f]
            order = sorted(positions,key=lambda i:-priority[i])
            for target,source in zip(positions,order):
                orders[arm][target]=parent[source]
    ranking = list(orders['ordered'])
    candidates = [i for i in range(min(4,n)) if formulas[0] and formulas[i]==formulas[0]]
    if candidates:
        winner = max(candidates,key=lambda i:prior[i]+.5*evidence['ordered'][i])
        gap = lambda arm: evidence[arm][winner]-evidence[arm][0]
        if winner and gap('ordered')>=np.log(9.) and gap('ordered')-gap('reversed')>=np.log(4.) and gap('mean')>0.:
            pos = ranking.index(parent[winner])
            ranking[0],ranking[pos] = ranking[pos],ranking[0]
    orders['energy_head'] = ranking
    return orders


def main():
    models = {}
    for mode in ADDUCT:
        models[mode] = {}
        for arm in ('mean','ordered'):
            with np.load(OUT/(mode+'_'+arm+'.npz'),allow_pickle=False) as saved:
                models[mode][arm]=dict(saved)
    for native in (False,True):
        queries,_ = bench.retrieval.panels(native)
        for name,truth,anchors,strength in bench.sources(native):
            q = queries.loc[queries.molecule_id.isin(truth.index)]
            predictions = query_pairs(q,models)
            records=[]
            for mid,answer in truth.items():
                parent = anchors[mid]
                base = scored_rank(parent,answer)
                use = predictions.get(mid,{})
                eligible = bool(use) and strength.get(mid,0.)<.825
                variants = rerank(parent,use if eligible else {},models)
                record=dict(molecule_id=mid,baseline=base,energy_pair=bool(use),eligible=eligible)
                for arm,order in variants.items():
                    if sorted(order)!=sorted(parent) or (arm!='energy_head' and order[:1]!=parent[:1]):
                        raise ValueError('Invalid ranked structure list')
                    record[arm] = scored_rank(order,answer) if order!=parent else base
                    record[arm+'_changed']=order!=parent
                    record[arm+'_head']=order[:1]!=parent[:1]
                records.append(record)
            table=pd.DataFrame(records).set_index('molecule_id')
            report=dict(queries=len(table),energy_pairs=int(table.energy_pair.sum()),eligible=int(table.eligible.sum()))
            for arm in ARMS:
                report[arm]=dict(bench.paired(table.baseline,table[arm]),changes=int(table[arm+'_changed'].sum()),
                                 head_changes=int(table[arm+'_head'].sum()))
            report['ordered_vs_mean']=bench.paired(table['mean'],table.ordered)
            report['ordered_vs_reversed']=bench.paired(table.reversed,table.ordered)
            table.to_parquet(OUT/(name+'_ranks.parquet'))
            (OUT/(name+'_report.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
            print(name,report['energy_pairs'],report['eligible'],
                  {a:round(report[a]['delta'],5) for a in ('ordered','energy_head','ordered_vs_mean','ordered_vs_reversed')},
                  flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
