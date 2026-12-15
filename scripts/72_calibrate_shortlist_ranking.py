"""Test whether early ranking evidence predicts profitable same-formula promotions."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.shortlist_ranking import FEATURES, PROMOTION_THRESHOLD, propose_promotions, stage_features
bench=import_module('45_validate_analogue_neighbors')
WORK=ROOT/'analog_research/isomer_replay'
SPECTRAL_FEATURES=['ridge_gap','energy_gap']


def panel(label,name):
    source=ROOT/'anchor_control_results'/name
    baseline=pd.read_csv(source/'shadow_query_ranks.csv').set_index('molecule_id')
    core=pd.read_parquet(source/'frozen_candidate_evidence.parquet')
    ridge=pd.read_parquet(WORK/f'{label}_ridge_scores.parquet')
    net=pd.read_parquet(WORK/f'{label}_external_energy_scores.parquet')
    scored=ridge.merge(net[['molecule_id','rank','analogue','control']],on=['molecule_id','rank'],
                       suffixes=('_ridge','_energy'),validate='one_to_one')
    prior_path=source/'submission_before_vt.csv'
    if not prior_path.is_file():
        prior_path=source/'layers/submission_before_vt.csv'
    previous=pd.read_csv(prior_path,dtype=str).set_index('molecule_id').smiles.str.split(';').to_dict()
    anchor=pd.read_csv(source/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles.str.split(';').to_dict()
    pairs=stage_features(anchor,previous,core)
    for alias,column in [('ridge_gap','analogue_ridge'),('energy_gap','analogue_energy'),
                         ('ridge_control','control_ridge'),('energy_control','control_energy')]:
        heads=scored.loc[scored['rank'].eq(1)].set_index('molecule_id')[column]
        scored[alias]=scored[column]-scored.molecule_id.map(heads)
    fields=['molecule_id','rank',*SPECTRAL_FEATURES,'ridge_control','energy_control']
    pairs=pairs.merge(scored[fields],on=['molecule_id','rank'],validate='one_to_one')
    truth=pairs.molecule_id.map(baseline.anchor_rank)
    pairs['anchor']=truth
    pairs['new_rank']=np.where(truth.eq(pairs['rank']),1,np.where(truth.between(1,pairs['rank']-1),truth+1,truth))
    pairs['delta']=1/pairs.new_rank.replace(0,np.inf)-1/truth.replace(0,np.inf)
    return pairs,baseline


def predict(model,test,columns,placebo=False):
    data=test.copy()
    if placebo:
        data[SPECTRAL_FEATURES]=data[['ridge_control','energy_control']].to_numpy()
    probability=model.predict_proba(data[columns])[:,1]
    data['probability']=probability
    data=data.sort_values(['probability','rank'],ascending=[False,True]).drop_duplicates('molecule_id')
    return data.set_index('molecule_id')


def score(trials, baseline):
    use=trials.loc[trials.probability>=PROMOTION_THRESHOLD]
    anchor=baseline.anchor_rank
    result=use.new_rank.reindex(anchor.index).fillna(anchor).astype('int64')
    changed=pd.Series(anchor.index.isin(use.index),index=anchor.index)
    return bench.validation.summarize(anchor,result,changed)


def fit(examples,columns):
    informative=examples.loc[examples.delta.ne(0)].copy()
    volume=informative.groupby('molecule_id')['rank'].transform('size').to_numpy()
    weights=np.abs(informative.delta.to_numpy())/volume
    weights/=weights.mean()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=600,random_state=261129))
    model.fit(informative[columns],informative.delta.gt(0),logisticregression__sample_weight=weights)
    return model,informative


def strict_diagnostics(data):
    """Stress-test transfer across assay sources and scaffolds with the fixed scoring threshold."""
    old=pd.read_csv(bench.OUT/'evaluation_labels.csv',usecols=['molecule_id','identity_group']).set_index('molecule_id')
    new_path=ROOT/'analog_research/prospective_edits/paired_ranks.csv'
    new=pd.read_csv(new_path,usecols=['molecule_id','group']).set_index('molecule_id')
    identities=pd.concat([old.identity_group,new.group])
    groups=pd.read_parquet(bench.CATALOG,columns=['identity_group','scaffold_group']).drop_duplicates()
    if not groups.identity_group.is_unique:
        raise ValueError('Identity groups span multiple scaffold partitions')
    scaffolds=identities.map(groups.set_index('identity_group').scaffold_group)
    rows=pd.concat([v[0] for v in data.values()],ignore_index=True)
    baseline=pd.concat([v[1] for v in data.values()])
    if not set(baseline.index).issubset(scaffolds.dropna().index):
        raise ValueError('Missing evaluation scaffold group')
    result={'scaffold_purge':{},'source_holdout':{}}
    for train,test in [('development','independent'),('independent','development')]:
        train_rows,_=data[train]
        query,test_base=data[test]
        prohibited=set(scaffolds.loc[test_base.index])
        allowed=train_rows.loc[~train_rows.molecule_id.map(scaffolds).isin(prohibited)]
        model,fitted=fit(allowed,FEATURES)
        result['scaffold_purge'][test]=dict(result=score(predict(model,query,FEATURES),test_base),
                                            training_queries=fitted.molecule_id.nunique(),
                                            excluded_queries=train_rows.molecule_id.nunique()-allowed.molecule_id.nunique())
    for source,group in baseline.groupby('source'):
        train_rows=rows.loc[~rows.molecule_id.isin(group.index)]
        test_rows=rows.loc[rows.molecule_id.isin(group.index)]
        model,fitted=fit(train_rows,FEATURES)
        result['source_holdout'][source]=dict(result=score(predict(model,test_rows,FEATURES),group),
                                             training_queries=fitted.molecule_id.nunique())
    return result


def main():
    names={'development':'shadow509','independent':'shadow509_independent'}
    data={label:panel(label,folder) for label,folder in names.items()}
    report={}
    for training, testing in [('development','independent'),('independent','development')]:
        examples, _=data[training]
        queries,baseline=data[testing]
        report[testing]={}
        for arm,columns in [('stage',FEATURES),('stage_and_spectra',FEATURES+SPECTRAL_FEATURES)]:
            model,targets=fit(examples,columns)
            predicted=predict(model,queries,columns)
            placebo=predict(model,queries,columns,placebo=True)
            report[testing][arm]=dict(real=score(predicted,baseline),control=score(placebo,baseline),
                       training_comparisons=len(targets),positive=int(targets.delta.gt(0).sum()))
            predicted.to_csv(WORK/f'{testing}_{arm}_calibration.csv')
            print(testing,arm,report[testing][arm]['real'],flush=True)
    all_examples=pd.concat([d[0] for d in data.values()],ignore_index=True)
    model,targets=fit(all_examples,FEATURES)
    weights=dict(features=FEATURES,threshold=PROMOTION_THRESHOLD,
                 mean=model.named_steps['standardscaler'].mean_.tolist(),
                 scale=model.named_steps['standardscaler'].scale_.tolist(),
                 coefficients=model.named_steps['logisticregression'].coef_[0].tolist(),
                 intercept=float(model.named_steps['logisticregression'].intercept_[0]),
                 training_molecules=240,informative_pairs=len(targets))
    test=predict(model,all_examples,FEATURES)
    expected=test.loc[test.probability>=PROMOTION_THRESHOLD,'rank'].sort_index()
    replay=propose_promotions(all_examples,weights).set_index('molecule_id')['rank'].sort_index()
    pd.testing.assert_series_equal(expected,replay)
    (WORK/'residual_calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    (WORK/'scoring_policy.json').write_text(json.dumps(weights,indent=2)+'\n')
    strict=strict_diagnostics(data)
    (WORK/'calibration_transfer.json').write_text(json.dumps(strict,indent=2)+'\n')
    print('Strict transfer', {test:{label:round(r['result']['delta'],6) for label,r in cases.items()}
                             for test,cases in strict.items()},flush=True)


if __name__=='__main__':
    main()
