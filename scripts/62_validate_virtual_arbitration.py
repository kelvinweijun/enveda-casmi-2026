"""Verify whether independent spectral evidence justifies keeping a pre-overlay candidate ahead."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.forward_spectrum import score_model as score_ridge
from casmi.scoring_identity import connectivity, scored_rank

bench = import_module('45_validate_analogue_neighbors')
reference = import_module('59_verify_rank_compaction')


def put_first(s, original):
    key = connectivity(s)
    return [s]+[x for x in original if connectivity(x)!=key][:24]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--shadow',type=Path,default=ROOT/'anchor_control_results/shadow509')
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out = args.shadow
    query = pd.read_parquet(out/'effective_query_spectra.parquet')
    labels = reference.resolve_smiles(bench.TRAIN,query)
    pre_vt = out/'submission_before_vt.csv'
    if not pre_vt.is_file():
        pre_vt = out/'layers/submission_before_vt.csv'
    prior = pd.read_csv(pre_vt,dtype=str).set_index('molecule_id').smiles.str.split(';')
    final = pd.read_csv(out/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';')
    ranks = pd.read_csv(out/'shadow_query_ranks.csv').set_index('molecule_id')
    evidence = pd.read_parquet(out/'frozen_candidate_evidence.parquet')
    if set(prior.index) != set(final.index) or set(prior.index) != set(labels):
        raise ValueError('End-to-end benchmark IDs do not match')
    different_leaders = {k for k in prior.index if connectivity(prior[k][0])!=connectivity(final[k][0])}
    trial = {mid:[prior[mid][0],final[mid][0]] for mid in sorted(different_leaders)}
    if not trial:
        raise ValueError('The benchmark contains no different leaders from virtual products')
    ridge = score_ridge(trial,query,ROOT/'analog_research/forward480',with_control=False)
    import torch
    from casmi.energy_spectrum import score_model as score_energy
    torch.set_num_threads(2)
    energy = score_energy(trial,query,ROOT/'analog_research/energy_model/energy_forward.pt',with_control=False)
    def gap(frame):
        split = frame.pivot(index='molecule_id',columns='rank',values='analogue')
        return split[1]-split[2]
    d1,d2 = gap(ridge),gap(energy)
    lib = evidence.groupby('molecule_id').library_max.max()
    main = evidence.loc[evidence.main_rank.eq(1)].groupby('molecule_id').smiles.agg(set)
    agrees = {m for m in different_leaders
              if connectivity(prior[m][0]) in {connectivity(s) for s in main.get(m,set())}}
    policies = {
        'protect_head': different_leaders,
        'strong_library': {m for m in different_leaders if lib.get(m,0.)>=.825},
        'forward_agreement': {m for m in different_leaders if min(d1.at[m],d2.at[m])>=.025},
        'library_and_forward': {m for m in different_leaders if lib.get(m,0.)>=.70 and min(d1.at[m],d2.at[m])>=.015},
        'main_retriever_agreement': agrees,
    }
    data = pd.DataFrame({'source':ranks.source,'anchor':ranks.anchor_rank})
    data['changed_head']=data.index.isin(different_leaders)
    data['ridge_gap']=d1
    data['energy_gap']=d2
    report = {}
    for name, eligible in policies.items():
        result = {mid:scored_rank(put_first(prior[mid][0],row) if mid in eligible else row,labels[mid])
                  for mid,row in final.items()}
        data[name]=pd.Series(result,dtype='int64')
        report[name] = {source:bench.validation.summarize(sub.anchor,sub[name],pd.Series(sub.index.isin(eligible),index=sub.index))
                        for source,sub in [('all',data),*data.groupby('source')]}
    data.to_csv(out/'virtual_arbitration_ranks.csv')
    (out/'virtual_arbitration_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['all'] for k,v in report.items()},flush=True)


if __name__=='__main__':
    main()
