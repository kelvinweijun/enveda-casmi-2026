"""Audit how much of the held-out rank-one error can be addressed by isomer reranking."""
import json
import sys
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.chemistry import neutral_mass

bench=import_module('45_validate_analogue_neighbors')
labels=import_module('59_verify_rank_compaction')


@lru_cache(maxsize=8000)
def structure(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        return None,np.nan
    return rdMolDescriptors.CalcMolFormula(mol),rdMolDescriptors.CalcExactMolWt(mol)


def panel(path):
    query=pd.read_parquet(path/'effective_query_spectra.parquet')
    query['measured_mass']=neutral_mass(query.precursor_mz.to_numpy(),query.adduct.to_numpy())
    mass=query.groupby('molecule_id').measured_mass.median()
    truth=labels.resolve_smiles(bench.TRAIN,query)
    saved=pd.read_csv(path/'shadow_query_ranks.csv').set_index('molecule_id')
    stage=pd.read_parquet(path/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
    lib=stage.groupby('molecule_id').library_max.max()
    answers=pd.read_csv(path/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';')
    rows=[]
    for mid,r in saved.iterrows():
        if r.anchor_rank==1:
            continue
        leader=answers[mid][0]
        f,m=structure(leader)
        expected_f,expected_m=structure(truth[mid])
        rows.append((mid,r.source,int(r.anchor_rank),f==expected_f,lib.get(mid,0.),
                     abs(m-mass[mid])*1e6/expected_m,abs(expected_m-mass[mid])*1e6/expected_m))
    wrong=pd.DataFrame(rows,columns=['molecule_id','source','rank','same_formula','library_max',
                                    'predicted_mass_error','true_mass_error'])
    result={}
    for source, cohort in [('all',saved),*saved.groupby('source')]:
        data=wrong if source=='all' else wrong.loc[wrong.source.eq(source)]
        found=data.loc[data['rank']>0]
        isomers=found.loc[found.same_formula]
        top8=isomers.loc[isomers['rank']<=8]
        rank_gain=lambda subset: float((1-1/subset['rank']).sum()/len(cohort))
        result[source]=dict(molecules=len(cohort),wrong_heads=len(data),answer_outside_top25=len(data)-len(found),
                            same_formula_errors=len(isomers),same_formula_top8=len(top8),
                            maximum_mrr_gain_for_same_formula_top8=rank_gain(top8),
                            cross_formula_errors=len(found)-len(isomers),
                            median_ppm_true=float(found.true_mass_error.median()) if len(found) else None,
                            median_ppm_incumbent=float(found.predicted_mass_error.median()) if len(found) else None)
    return wrong,result


def main():
    RDLogger.DisableLog('rdApp.*')
    out=ROOT/'analog_research/shortlist_errors'
    out.mkdir(exist_ok=True)
    for name in ('shadow509','shadow509_independent'):
        rows,report=panel(ROOT/'anchor_control_results'/name)
        rows.to_csv(out/f'{name}_errors.csv',index=False)
        (out/f'{name}_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(name,json.dumps(report['all']),flush=True)


if __name__=='__main__':
    main()
