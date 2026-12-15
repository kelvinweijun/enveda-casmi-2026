"""How often could a preference for listed structures have hurt a correct rank one?"""
import json
from pathlib import Path
import pandas as pd
from rdkit import RDLogger
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
OUT=DATA/'silver_dec15'


def main():
    RDLogger.DisableLog('rdApp.*')
    t=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                      columns=['inchikey14','scorer_key','n_spectra'])
    t=t[t.n_spectra>0]
    known=set(t.inchikey14)|set(t.scorer_key)
    observed=pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet')
    truth={i.replace('/','__'):connectivity(s) for i,s in observed.answer.items()}
    truth.update(pd.read_csv(OUT/'family_ranks.csv').set_index('mid').identity.to_dict())
    rankings=json.loads((DATA/'silver_dec14/availability/input.json').read_bytes())
    results=pd.read_csv(OUT/'transfer_edits.csv').query("rule=='unseen_to_known'").set_index(['panel','mid'])
    records=[]
    for r in rankings:
        panel,mid=r['panel'],r['mid']
        y=mid if panel=='stress' else truth[mid]
        assert y and len(y)==14
        x=results.loc[(panel,mid)]
        keys=r['keys']
        forms=r['forms']
        candidates=[j+1 for j,k in enumerate(keys) if j>0 and k in known and forms[j] and forms[j]==forms[0]]
        possible=bool(candidates and keys[0] not in known)
        eligible=bool(possible and x.eligible)
        records.append(dict(panel=panel,mid=mid,source=r['source'],identity=y,catalogued=y in known,
            first=r['base']==1,possible=possible,eligible=eligible,at_risk=eligible and r['base']==1,
            blind_win=eligible and r['base']==candidates[0],blind_loss=eligible and r['base']==1,
            learned_edit=x.edit,learned_win=x.win,learned_loss=x.loss))
    d=pd.DataFrame(records)
    assert len(d)==1091 and (d.learned_edit<=d.eligible).all()
    d.to_csv(OUT/'exposure_placebo.csv',index=False)
    cols=['first','possible','eligible','at_risk','blind_win','blind_loss','learned_edit','learned_win','learned_loss']
    g=d.groupby(['panel','catalogued'])
    summary=g[cols].sum()
    summary.insert(0,'n',g.size())
    summary.to_csv(OUT/'exposure_placebo_summary.csv')
    print(summary.to_string())
    print('unique',d.identity.nunique(),'unique learned wins',d[d.learned_win].identity.nunique())
    print('all',d[cols].sum().to_dict())


if __name__=='__main__':
    main()
