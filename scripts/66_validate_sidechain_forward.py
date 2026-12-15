"""Test forward spectral ranking of side-chain candidates and quantify additional coverage."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.forward_spectrum import score_model
from casmi.scoring_identity import connectivity

bench=import_module('45_validate_analogue_neighbors')
challenge=import_module('49_challenge_spectral_edits')
evidence=import_module('58_compare_edit_evidence')
RESEARCH=ROOT/'analog_research'


def main():
    RDLogger.DisableLog('rdApp.*')
    out=RESEARCH/'sidechain'
    mapping=pd.read_parquet(bench.CATALOG,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
    blocked=set(pd.read_csv(bench.OUT/'evaluation_labels.csv').identity_group)
    query,truth=challenge.make_queries(mapping,blocked)
    truth=truth.set_index('molecule_id')
    existing=pd.read_csv(out/'sidechain_ranks.csv').set_index('molecule_id')
    if not truth.group.equals(existing.group):
        raise ValueError('Side-chain diagnostics refer to a different holdout')
    proposals=pd.read_parquet(out/'true_spectrum_sidechain_proposals.parquet')
    candidates={m:group.smiles.tolist() for m,group in proposals.groupby('molecule_id',sort=False)}
    scores=score_model(candidates,query,RESEARCH/'forward480')
    rows=proposals.merge(scores[['molecule_id','smiles','analogue','control']],on=['molecule_id','smiles'],
                         validate='one_to_one')
    if len(rows)!=len(proposals):
        raise ValueError('Every side-chain candidate needs a forward score')
    rows['key']=rows.smiles.map(connectivity)
    rows['forward']=rows.score+.20*rows.analogue
    rows['placebo']=rows.score+.20*rows.control
    rows.to_parquet(out/'forward_candidates.parquet',index=False)
    ranks=truth[['source']].copy()
    for name, column in [('original','score'),('forward','forward'),('placebo','placebo')]:
        ranks[name]=evidence.predicted_ranks(rows,truth.truth,column)
    expanded=pd.read_csv(RESEARCH/'screening_forward_edits/prospective_ranks.csv').set_index('molecule_id').real_blend
    ranks['expanded']=expanded
    report={}
    for src,v in ranks.groupby('source'):
        stats=bench.validation.summarize(v.original,v.forward,v.original.ne(v.forward))
        alternative=bench.validation.summarize(v.original,v.placebo,v.original.ne(v.placebo))
        report[src]=dict(compared_to_raw=stats,placebo=alternative,
                         top25=int(v.forward.gt(0).sum()),top1=int(v.forward.eq(1).sum()),
                         added_to_expanded=int((v.expanded.eq(0)&v.forward.gt(0)).sum()),
                         raw_rank_replay_disagreements=int(v.original.ne(existing.true_spectrum.loc[v.index]).sum()))
    ranks.to_csv(out/'forward_ranks.csv')
    (out/'forward_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
