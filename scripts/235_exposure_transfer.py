"""Stress-test a frozen mixed-membership rule against all previously saved top-eight inputs."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research'
OUT=DATA/'silver_dec15'


def choose(forms,keys,neural,known,rule):
    if len(keys)<2 or len(keys)!=len(neural) or not forms[0]:
        return 1
    old=keys[0] in known
    for j in range(1,len(keys)):
        if forms[j]!=forms[0] or not neural[j]>neural[0]:
            continue
        new=keys[j] in known
        if rule=='mixed' and old==new:
            continue
        if rule=='known_to_unseen' and (not old or new):
            continue
        if rule=='unseen_to_known' and (old or not new):
            continue
        if rule=='neither' and (old or new):
            continue
        return j+1
    return 1


def main():
    ref=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key','n_spectra'])
    known=set(ref[ref.n_spectra>0].inchikey14)|set(ref[ref.n_spectra>0].scorer_key)
    inputs=json.loads((DATA/'silver_dec14/availability/input.json').read_bytes())
    lib=pd.read_csv(DATA/'silver_dec14/reference_veto/evidence.csv')
    strongest=lib[lib['mode']=='cross_library'].groupby('mid').score.max().to_dict()
    rows=[]
    for x in inputs:
        strength=strongest.get(x['mid'],0.) if x['panel']=='mixed' else x['lib']
        eligible=len(x['neural'])>=2 and strength<.80
        for rule in ['all','mixed','known_to_unseen','unseen_to_known','neither']:
            dest=choose(x['forms'],x['keys'],x['neural'],known,rule) if eligible else 1
            before=x['base']
            new={1:dest,dest:1}.get(before,before)
            delta=(1/new if new else 0)-(1/before if before else 0)
            rows.append(dict(mid=x['mid'],panel=x['panel'],source=x['source'],rule=rule,
                 eligible=eligible,edit=dest>1,win=delta>0,loss=delta<0,before=before,new=new,delta=delta))
    d=pd.DataFrame(rows)
    assert len(d)==5*1091
    d.to_csv(OUT/'transfer_edits.csv',index=False)
    grouped=d.groupby(['panel','source','rule']).agg(n=('mid','size'),eligible=('eligible','sum'),
                 edits=('edit','sum'),wins=('win','sum'),losses=('loss','sum'),mrr=('delta','mean'))
    grouped.to_csv(OUT/'transfer_edits_summary.csv')
    print(grouped.xs('mixed',level='rule').round(5).to_string())
    print(d.groupby(['panel','rule'])[['win','loss']].sum().to_string())


if __name__=='__main__':
    main()
