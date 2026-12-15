"""Locate retrieval bottlenecks before scoring on the three frozen external panels."""
from pathlib import Path
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

DATA=Path(__file__).resolve().parents[1]/'analog_research'
DAY=DATA/'silver_dec14'
PATHS={'GNPS':('external_structure_benchmark','full_pubchem/external'),
       'MassBank':('massbank_external_panel','pubchem_confirmation/windows'),
       'confirmation':('outside_pool/confirmation','outside_pool/confirmation/windows')}


def main():
    RDLogger.DisableLog('rdApp.*')
    audit=pd.read_csv(DAY/'recall/audit.csv')
    rows=[]
    for name,(src,window) in PATHS.items():
        truth=pd.read_parquet(DATA/src/'truth.parquet')
        base=DATA/'outside_pool'/('confirmation' if name=='confirmation' else '')
        for r in audit[(audit.source==name)&~audit.in_pool&(audit.new_rank==0)].itertuples():
            answer=truth.loc[r.mid]
            mol=Chem.MolFromSmiles(answer.normalized_smiles)
            raw=Chem.MolToInchiKey(mol)[:14]
            targets={r.identity,raw}
            f=pd.read_parquet(base/'scores'/(r.mid+'.parquet'),columns=['origin','precursor','inchikey14'])
            prec=f.precursor.iloc[0]
            ppm=(CalcExactMolWt(mol)-prec)*1e6/prec
            paid=f.loc[f.origin=='database','inchikey14'].isin(targets).any()
            w=pd.read_parquet(DATA/window/(r.mid+'.parquet'),columns=['mass'])
            ann=pd.read_parquet(base/'priors'/(r.mid+'.parquet'),columns=['inchikey14'])
            assert len(w)==len(ann)
            w['inchikey14']=ann.inchikey14.to_numpy()
            w=w[w.inchikey14.isin(targets)]
            if paid:
                stage='ranking'
            elif abs(ppm)>10 and (w.empty or (abs(w.mass-prec)>prec*1e-5).all()):
                stage='mass_window'
            elif w.empty:
                stage='no_key_match'
            else:
                stage='prefilter'
            rows.append(dict(mid=r.mid,source=name,institution=answer.get('library',answer.get('source_institution')),
                             stage=stage,ppm=ppm,alias=raw!=r.identity))
    d=pd.DataFrame(rows)
    assert len(d)==70
    (DAY/'cross_source').mkdir(exist_ok=True)
    d.to_csv(DAY/'cross_source/stages.csv',index=False)
    print(pd.crosstab(d.source,d.stage))
    print(pd.crosstab(d.institution,d.stage).sort_values('ranking',ascending=False).head(15))


if __name__=='__main__':
    main()
