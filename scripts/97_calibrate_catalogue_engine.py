"""Fit and cross-validate an open-catalogue ranker with molecule-disjoint validation panels."""
import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import rank,raw_key,scoring_order
from casmi.catalogue_calibration import fit_residual
from casmi.compact_spectral import score_model
from casmi.fragment_differences import encode_spectra
from casmi.scoring_identity import connectivity,scored_rank

catalog=import_module('86_validate_mass_catalog')


def add_spectral_features(frame, inputs, out):
    weight=ROOT/'analog_research/fragment_difference_fit/with_differences.npz'
    pins={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (inputs,weight)}
    cache=out/'fine_scores.parquet'
    receipt=out/'fine_inputs.json'
    joins=['molecule_id','smiles']
    if cache.is_file() and receipt.is_file() and json.loads(receipt.read_bytes())==pins:
        scores=pd.read_parquet(cache)
    else:
        queries=[q.assign(molecule_id=name+'/'+q.molecule_id) for name,_,q,_ in catalog.panels()]
        pools=frame.drop_duplicates(joins).groupby('molecule_id',sort=False).smiles.agg(list).to_dict()
        scored=score_model(pools,pd.concat(queries,ignore_index=True),weight,encoder=encode_spectra,with_control=False)
        scores=scored[joins].assign(fine=scored.analogue.where(scored.eligible))
        scores.to_parquet(cache,index=False)
        receipt.write_text(json.dumps(pins,indent=2)+'\n',encoding='utf8')
    return frame.merge(scores,on=joins,how='left',validate='many_to_one')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--features-only',action='store_true')
    args=cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    research=ROOT/'analog_research'
    directory=research/'catalogue_engine_replay'
    out=research/'catalogue_calibration'
    out.mkdir(exist_ok=True)
    inputs=directory/'catalogue_features.parquet'
    frame=add_spectral_features(pd.read_parquet(inputs),inputs,out)
    if args.features_only:
        print('Fine-mass model scored',int(frame.fine.notna().sum()),'rows for',frame.molecule_id.nunique(),'molecules',flush=True)
        return
    truth=pd.read_parquet(directory/'confirmed.parquet')
    aliases=pd.read_parquet(catalog.replay.bench.CATALOG,columns=['inchikey14','scorer_key']).drop_duplicates()
    scorer_keys=truth.answer.map(connectivity)
    allowed=set(scorer_keys)
    by_key=aliases.loc[aliases.scorer_key.isin(allowed)].groupby('scorer_key').inchikey14.agg(set).to_dict()
    equivalent={mid:by_key.get(scorer_keys.at[mid],set())|{raw_key(s),scorer_keys.at[mid]} for mid,s in truth.answer.items()}
    ordered=scoring_order(frame)
    positive=np.asarray([key in equivalent[mid] for mid,key in zip(ordered.molecule_id,ordered.inchikey14)])
    report,settings={},{}
    for panel in ('archive','development','independent'):
        test=set(truth.index[truth.panel==panel])
        train=~ordered.molecule_id.isin(test).to_numpy()
        config=fit_residual(ordered.loc[train],positive[train])
        settings[panel]=config
        choices=rank(frame.loc[frame.molecule_id.isin(test)],config)
        ranks=pd.Series({mid:scored_rank(v,truth.answer.at[mid]) for mid,v in choices.items()})
        base=truth.loc[ranks.index,'rank']
        changed=ranks.ne(base)
        result=catalog.replay.bench.validation.summarize(base,ranks,changed)
        result['fitted_queries']=config['molecules']
        result['genuine_misses_recovered']=int((base.eq(0)&ranks.gt(0)).sum())
        result['correct_answers_dropped']=int((base.gt(0)&ranks.eq(0)).sum())
        report[panel]=result
        pd.DataFrame(dict(original=base,calibrated=ranks,source=truth.loc[ranks.index,'source'])).to_csv(out/f'{panel}_ranks.csv')
        print(panel,'fixed and fitted MRR',base.replace(0,np.inf).rdiv(1).mean(),result['mrr'],
              'wins/losses',result['wins'],result['losses'],flush=True)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    # Prospective deployment uses the model fitted without the independent 144 molecules.
    (out/'catalogue_calibration.json').write_text(json.dumps(settings['independent'],indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
