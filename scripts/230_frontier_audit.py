"""Retrospective comparison of rank-only proxies and measured public submissions.

Exclude Diverse Slot because it changes the shortlist. The five proxy cohorts here are reused research data. This is not fresh validation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'analog_research'
OUT=D/'silver_dec15'
EARLY=D/'silver_dec13'
LAST=D/'silver_dec14'
PATHS=dict(GNPS='external_structure_benchmark',MassBank='massbank_external_panel',
           confirmation='outside_pool/confirmation',prospective_natural_products='prospective_natural_products',
           tims_reference_validation='tims_reference_validation')
RECEIPTS=dict(iter17=EARLY/'control',lotus=EARLY/'isomer',scaled=EARLY/'scaled',
              scaled_lotus=EARLY/'scaled_isomers',direct=EARLY/'first_533',majority=EARLY/'majority_533',
              availability=LAST/'availability',protected=LAST/'protected')


def scores():
    rows={}
    for name,folder in RECEIPTS.items():
        result=json.loads((folder/('scoring_v2' if name=='protected' else 'scoring')/'status.json').read_bytes())
        ref=result['calibration_ref']
        row=result['submissions'][str(ref)]
        rows[name]=(ref,float(row['score']) if row['status']=='COMPLETE' else np.nan)
    return rows


def data():
    d=pd.read_csv(EARLY/'second_slot/matched_ranks.csv').set_index('mid')
    scaled=pd.read_csv(EARLY/'scaled_isomers/mixed.csv').set_index('mid').loc[d.index]
    assert (scaled.base==d.iter17).all() and (scaled.combined==d.scaled_lotus).all()
    d['scaled']=scaled.scaled
    late=pd.read_csv(OUT/'final_comparison.csv').set_index('mid').loc[d.index]
    assert (d.lotus==late.lotus).all()
    d[['availability','protected']]=late[['availability','protected']]
    assert len(d)==d.identity.nunique()==369
    truth=[]
    for src,path in PATHS.items():
        t=pd.read_parquet(D/path/'truth.parquet').loc[d.index[d.source==src]].copy()
        t['origin']=t.get('library',t.get('source_institution',src))
        truth.append(t[['origin','normalized_smiles','identity']])
    t=pd.concat(truth).loc[d.index]
    assert (t.identity==d.identity).all()
    d['origin']=t.origin.fillna(d.source)
    def scaffold(smiles):
        m=Chem.MolFromSmiles(smiles)
        s=MurckoScaffold.GetScaffoldForMol(m)
        if not s.GetNumAtoms():
            return 'acyclic'
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(s))
    d['family']=t.normalized_smiles.map(scaffold)
    return d


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    d=data()
    results=scores()
    rr=1/d[list(results)].replace(0,np.inf)
    assert rr.eq(0).eq(rr.lotus.eq(0),axis=0).all().all()
    d.to_csv(OUT/'family_ranks.csv')
    records=[]
    for name,(ref,score) in results.items():
        change=rr[name]-rr.lotus
        wins=change>0
        worst={}
        for by in ('source','origin','family'):
            sums=change.groupby(d[by]).sum()
            counts=change.groupby(d[by]).size()
            worst['drop_one_'+by]=((change.sum()-sums)/(len(d)-counts)).min()
        records.append(dict(name=name,ref=ref,public=score,public_delta=score-results['lotus'][1],
                            local_delta=change.mean(),known_delta=change[d.in_train].mean(),
                            novel_delta=change[~d.in_train].mean(),wins=wins.sum(),losses=(change<0).sum(),
                            novel_wins=(wins&~d.in_train).sum(),families_won=d.loc[wins,'family'].nunique(),
                            origins_won=d.loc[wins,'origin'].nunique(),**worst))
    report=pd.DataFrame(records).set_index('name')
    report.to_csv(OUT/'public_vs_proxy.csv')
    print(report.round(5).to_string())
    opportunities=[]
    for name,sub in [('all',d),('known',d[d.in_train]),('unseen',d[~d.in_train])]:
        panel=rr.loc[sub.index]
        actual=panel.lotus
        opportunities.append(dict(group=name,n=len(sub),top1=(sub.lotus==1).sum(),
                  second=(sub.lotus==2).sum(),third_to_eighth=sub.lotus.between(3,8).sum(),
                  lower=(sub.lotus>8).sum(),absent=(sub.lotus==0).sum(),
                  best_whole_file=panel.mean().max(),base=actual.mean(),
                  oracle_per_case=panel.max(axis=1).mean(),unchanged=(panel.nunique(axis=1)==1).sum()))
    reach=pd.DataFrame(opportunities)
    reach.to_csv(OUT/'opportunity.csv',index=False)
    print(reach.to_string(index=False))


if __name__=='__main__':
    main()
