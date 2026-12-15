"""Build an institution-stratified MassBank confirmation set without using candidate availability."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.chemistry import neutral_mass
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
OUT=DATA/'massbank_external_panel'
SOURCE=DATA/'massbank_reference/spectra.parquet'
SOURCE_SHA='6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477'


def energy(raw):
    if isinstance(raw,(float,int)):
        return float(raw)
    match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(?:eV)?\s*',str(raw),re.I)
    return float(match[1]) if match else np.nan


def make_panel(reserved=None):
    with SOURCE.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SOURCE_SHA:
            raise ValueError('Unexpected MassBank release')
    catalogue=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                              columns=['inchikey14','scorer_key'])
    keys=set(catalogue.inchikey14.dropna()) | set(catalogue.scorer_key.dropna())
    keys.update(pd.read_parquet(ROOT/'tools/_compdl/train.parquet',columns=['inchikey14']).inchikey14.dropna().unique())
    old=pd.read_parquet(DATA/'external_structure_benchmark/truth.parquet')
    keys.update(old.identity)
    keys.update(Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in old.normalized_smiles)
    if reserved is not None:
        keys.update(reserved.identity)
        keys.update(Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in reserved.normalized_smiles)
    fields=['spectrum_id','source_institution','smiles','inchikey','adduct','precursor_mz','num_peaks','license','instrument_type','collision_energy']
    meta=pd.read_parquet(SOURCE,columns=fields).dropna(subset=['smiles','inchikey','source_institution']).copy()
    meta=meta.loc[~meta.inchikey.str[:14].isin(keys) & meta.adduct.isin(['[M+H]+','[M-H]-'])
                  & meta.precursor_mz.between(150,950) & meta.num_peaks.ge(5)].copy()
    meta['identity']=meta.smiles.map({s:connectivity(s) for s in meta.smiles.unique()})
    meta=meta.loc[meta.identity.notna() & ~meta.identity.isin(keys)].copy()
    meta['mass']=meta.smiles.map({s:CalcExactMolWt(Chem.MolFromSmiles(s)) for s in meta.smiles.unique()})
    measured=neutral_mass(meta.precursor_mz.to_numpy(),meta.adduct.to_numpy())
    meta=meta.loc[np.abs(measured-meta.mass)<=np.maximum(.004,meta.mass*15e-6)]
    meta['stratum']=np.select([meta.source_institution.eq('RIKEN_NPDepo'),meta.source_institution.eq('MUI'),
                               meta.source_institution.eq('Eawag')],['RIKEN NPDepo','MUI','Eawag'],default='other institutions')
    full=pd.read_parquet(SOURCE,columns=['spectrum_id','mzs','intensities'],filters=[('spectrum_id','in',meta.spectrum_id.unique().tolist())])
    joined=meta.merge(full,on='spectrum_id',validate='one_to_one')
    joined['usable']=[int(np.count_nonzero((np.asarray(m)<p-1.5)&(np.asarray(j)>0))) for m,j,p in zip(
        joined.mzs,joined.intensities,joined.precursor_mz)]
    joined=joined.loc[joined.usable.ge(5)].copy()
    if reserved is not None:
        masses=np.asarray([CalcExactMolWt(Chem.MolFromSmiles(s)) for s in
                           pd.concat([old,reserved]).normalized_smiles])
        joined=joined[joined.mass.between(150,550)&joined.mass.map(
            lambda x:np.min(np.abs(masses-x))>.01)].copy()
    chosen=(joined.sort_values('spectrum_id').drop_duplicates('identity').sort_values('identity')
            .sample(frac=1.,random_state=261205 if reserved is None else 261212))
    if reserved is not None:
        chosen=chosen.assign(mass_group=chosen.mass.round(3)).drop_duplicates('mass_group')
    chosen=chosen.groupby('stratum',sort=False).head(12 if reserved is None else 20)
    joined=joined.merge(chosen[['identity','stratum']].drop_duplicates(),on=['identity','stratum'])
    joined['collision_energy_ev']=joined.collision_energy.map(energy)
    joined=(joined.sort_values(['usable','spectrum_id'],ascending=[False,True],kind='stable')
            .drop_duplicates(['identity','adduct','collision_energy_ev','instrument_type'])
            .groupby('identity',sort=False).head(4).copy())
    joined['molecule_id']=joined.identity.map(lambda k:'mb_'+hashlib.sha256(k.encode()).hexdigest()[:16])
    joined['ionization_mode']=np.where(joined.adduct.eq('[M-H]-'),'negative','positive')
    joined.rename(columns={'mzs':'ms2_mzs','intensities':'ms2_normalized_intensities','smiles':'normalized_smiles'},inplace=True)
    joined['ms2_normalized_intensities']=joined.ms2_normalized_intensities.map(
        lambda a:np.asarray(a,np.float32)/max(float(np.max(a)),1e-12))
    truths=joined.drop_duplicates('molecule_id').set_index('molecule_id')[['identity','normalized_smiles','stratum','source_institution','license']]
    queries=joined[['molecule_id','spectrum_id','adduct','precursor_mz','ionization_mode','instrument_type','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']]
    if set(truths.identity)&keys or truths.index.has_duplicates or len(truths)!=len(chosen):
        raise ValueError('Invalid blind MassBank panel')
    return queries,truths


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    queries,truths=make_panel()
    queries.to_parquet(OUT/'queries.parquet',index=False)
    truths.to_parquet(OUT/'truth.parquet')
    summary={'molecules':len(truths),'spectra':len(queries),'strata':truths.stratum.value_counts().to_dict(),
             'source_sha256':SOURCE_SHA,'seed':261205}
    (OUT/'panel.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(summary,flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
