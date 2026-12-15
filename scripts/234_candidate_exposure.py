"""Compare rank swaps based on candidate catalogue membership without consulting the answer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research'
OUT=DATA/'silver_dec15'
DAY=DATA/'silver_dec14'


def propose(pairs,keys,known,slot,gate,rule):
    if pairs is None or len(keys)<=slot:
        return slot
    old=keys[slot-1] in known
    for p in pairs:
        new=keys[p.dest-1] in known
        if gate=='both' and not (old and new):
            continue
        if gate=='neither' and (old or new):
            continue
        if gate=='challenger' and not new:
            continue
        if gate=='mixed' and old==new:
            continue
        if rule=='joint' and p.lowest>0 and p.centered>1 and p.neural>0:
            return p.dest
        if rule=='unanimous' and p.votes==3:
            return p.dest
        if rule=='neural' and p.neural>0:
            return p.dest
    return slot


def main():
    ref=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key','n_spectra'])
    known=set(ref[ref.n_spectra>0].inchikey14)|set(ref[ref.n_spectra>0].scorer_key)
    lists=json.loads((DAY/'availability/input.json').read_bytes())
    inputs={x['mid']:x['keys'] for x in lists if x['panel']=='mixed'}
    spectral=pd.read_csv(DAY/'reference_veto/evidence.csv')
    spectral=spectral[spectral['mode']=='cross_library'].groupby('mid').score.max()
    m=pd.read_csv(OUT/'mass_matched/pair_margins.csv')
    # Remove labels entirely before generating proposals.
    m=m.drop(columns=['base'])
    groups={(mid,slot):list(g.sort_values('dest').itertuples()) for (mid,slot),g in m.groupby(['mid','slot'])}
    rows=[]
    for mid,keys in inputs.items():
        for slot in (1,2):
            for gate in ('all','both','neither','mixed','challenger'):
                for rule in ('joint','unanimous','neural'):
                    dest=propose(groups.get((mid,slot)),keys,known,slot,gate,rule)
                    rows.append(dict(mid=mid,slot=slot,gate=gate,rule=rule,dest=dest,
                                     strong_reference=spectral.get(mid,0)>=.80))
    labels=pd.read_csv(OUT/'family_ranks.csv')[['mid','lotus','in_train','source']]
    d=pd.DataFrame(rows).merge(labels,on='mid',validate='many_to_one')
    assert len(d)==369*2*5*3
    results=[]
    for protect in [False,True]:
        a=d.copy()
        a['protect']=protect
        if protect:
            a.loc[a.strong_reference,'dest']=a.slot
        a['edited']=a.dest!=a.slot
        a['new']=np.select([a.lotus==a.slot,a.lotus==a.dest],[a.dest,a.slot],default=a.lotus)
        a['delta']=1/a.new.replace(0,np.inf)-1/a.lotus.replace(0,np.inf)
        a['win']=a.delta>0
        a['loss']=a.delta<0
        a['unseen_win']=a.win & ~a.in_train
        a['unseen_loss']=a.loss & ~a.in_train
        results.append(a)
    all_rows=pd.concat(results,ignore_index=True)
    all_rows.to_csv(OUT/'exposure_ranks.csv',index=False)
    summary=all_rows.groupby(['slot','gate','rule','protect']).agg(
        edits=('edited','sum'),wins=('win','sum'),losses=('loss','sum'),
        unseen_wins=('unseen_win','sum'),unseen_losses=('unseen_loss','sum'),mrr=('delta','mean'))
    summary.to_csv(OUT/'exposure_summary.csv')
    print(summary.loc[1].round(5).to_string())


if __name__=='__main__':
    main()
