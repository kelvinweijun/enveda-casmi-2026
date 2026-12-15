"""Whole-file stress test inspired by Kaggle thread 767364.

Spectrum-source exposure and PubChemLite publication coverage are proxies, not
the competition's novelty labels. The inherited candidate sets are fixed.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research'
BASE=DATA/'silver_dec13'
OUT=BASE/'second_slot'


def data():
    d=pd.read_csv(BASE/'scaled_isomers/mixed.csv')[['mid','source','base']]
    parent=pd.read_csv(BASE/'parent_comparison/ranks.csv').query("panel=='mixed'")
    flags=pd.read_csv(BASE/'first_risk/swaps.csv').query("panel=='mixed' and scale==0.31")
    truth=pd.read_csv(BASE/'transfer/ranks.csv').query("policy=='fused'")
    d=d.merge(parent[['mid','control','scaled','direct']],on='mid',validate='one_to_one')
    d=d.merge(flags[['mid','before','majority']],on='mid',validate='one_to_one')
    d=d.merge(truth[['mid','identity']],on='mid',validate='one_to_one')
    assert len(d)==d.identity.nunique()==369 and d.before.equals(d.control)
    d['majority']=d.before.where(~(d.majority & d.before.isin([1,2])),3-d.before)
    d=d.rename(columns={'base':'iter17','control':'lotus','scaled':'scaled_lotus'})
    models=['lotus','iter17','scaled_lotus','direct','majority']
    assert all(d[col].eq(0).equals(d.lotus.eq(0)) for col in models)
    t=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                      columns=['scorer_key','n_spectra'])
    d['in_train']=d.identity.isin(t.loc[t.n_spectra.gt(0),'scorer_key'])
    doc=pd.read_parquet(DATA/'pubchemlite_reference/pubchemlite_popularity.parquet')
    d['papers']=d.identity.map(doc.groupby('key').pubmed_count.max())
    d['coverage']=np.select([d.papers.isna(),d.papers.eq(0),d.papers.le(9)],
                            ['unknown','none','1-9'],default='10+')
    return d,models


def main():
    OUT.mkdir(exist_ok=True)
    d,models=data()
    rr=1/d[models].replace(0,np.inf)
    d.to_csv(OUT/'matched_ranks.csv',index=False)
    by=[]
    for category in ['in_train','coverage','source']:
        for key,g in d.groupby(category):
            scores=rr.loc[g.index]
            by.append(dict(category=category,group=key,n=len(g),**scores.mean().to_dict()))
    groups=pd.DataFrame(by)
    groups.to_csv(OUT/'groups.csv',index=False)
    print(groups.round(5).to_string(index=False))
    # Fixed submitted file per scenario. Never choose the better answer per molecule.
    scenarios={'observed':rr.mean()}
    for frac in (.25,.50,.75):
        scenarios[f'training_share_{frac}']=frac*rr[d.in_train].mean()+(1-frac)*rr[~d.in_train].mean()
    for low in (.25,.50,.75):
        # Missing counts remain a separate stratum with their original share.
        u=d.papers.isna()
        scenarios[f'low_publication_share_{low}']=u.mean()*rr[u].mean()+(1-u.mean())*(
            low*rr[d.papers.lt(10)].mean()+(1-low)*rr[d.papers.ge(10)].mean())
    for source in sorted(d.source.unique()):
        scenarios['without_'+source]=rr[d.source.ne(source)].mean()
    scores=pd.DataFrame(scenarios).T
    scores.to_csv(OUT/'scenarios.csv')
    results=[]
    for col in models[1:]:
        delta=rr[col]-rr.lotus
        whole=scores[['lotus',col]].max(axis=1)
        results.append(dict(second=col,wins=int(delta.gt(0).sum()),losses=int(delta.lt(0).sum()),
                            equal=int(delta.eq(0).sum()),lowest_pair=whole.min(),
                            best_increment=(whole-scores.lotus).max(),scenarios_better=int((whole>scores.lotus+1e-10).sum())))
    pairs=pd.DataFrame(results)
    print(pairs.round(6).to_string(index=False))
    pairs.to_csv(OUT/'pairs.csv',index=False)
    print('Absent from all candidate lists',int(d.lotus.eq(0).sum()))


if __name__=='__main__':
    main()
