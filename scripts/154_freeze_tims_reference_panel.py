"""Freeze a same-instrument test from ReFRAME standards absent from both fitted spectrum encoders."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.chemistry import PROTON
from casmi.diagnostic_fingerprints import load_models
from casmi.isomer_disagreement import formula
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
OUT=DATA/'tims_reference_validation'
GNPS=DATA/'gnps_reference'
TRAIN_IDS=ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
LIBRARY='GNPS-REFRAME-DRUG-CCS-LIBRARY'


def freeze():
    source=pd.read_parquet(GNPS/'gnps_cc0_trainschema.parquet',
                           filters=[('library','=',LIBRARY),('adduct','=','[M+H]+')])
    keys=pd.read_parquet(TRAIN_IDS,columns=['inchikey14','scorer_key','identity_group'])
    fitted=set()
    for d in ('diagnostic_fingerprints','native_fingerprints'):
        fitted.update(pd.read_parquet(DATA/d/'fitted_identities.parquet',columns=['identity_group']).identity_group)
    excluded=keys.loc[keys.identity_group.isin(fitted)]
    aliases=set(excluded.inchikey14)|set(excluded.scorer_key)
    earlier=pd.concat([pd.read_parquet(DATA/d/'truth.parquet').normalized_smiles for d in
        ('targetmol_holdout','prospective_natural_products','external_structure_benchmark','massbank_external_panel')]
        +[pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet').answer])
    used_formula={formula(s) for s in earlier}
    source=source.loc[~source.inchikey14.isin(aliases)&~source.molecular_formula.isin(used_formula)].copy()
    source['identity']=source.normalized_smiles.map({s:connectivity(s) for s in source.normalized_smiles.unique()})
    source=source.loc[source.identity.notna()&~source.identity.isin(aliases)]
    exact={s:CalcExactMolWt(Chem.MolFromSmiles(s)) for s in source.normalized_smiles.unique()}
    neutral=source.precursor_mz-PROTON
    usable=[]
    for row in source.itertuples():
        mz=np.asarray(row.ms2_mzs);v=np.asarray(row.ms2_normalized_intensities)
        keep=(mz>=30.)&(mz<row.precursor_mz-1.5)&(v>=.01*v.max())
        usable.append(int(keep.sum()))
    source['n_fragments']=usable
    source=source.loc[neutral.between(150.,950.) & (neutral.sub(source.normalized_smiles.map(exact)).abs()
                      <=np.maximum(.004,15.e-6*neutral)) & source.n_fragments.ge(5)].copy()
    natural=set(pd.read_parquet(DATA/'mass_catalog/coconut.parquet',columns=['inchikey14']).inchikey14)
    natural.update(pd.read_parquet(ROOT/'tools/_lotus/candidates_lotus.parquet',columns=['inchikey14']).inchikey14)
    inventory=source.sort_values('spectrum_id').drop_duplicates('identity').copy()
    inventory['stratum']=np.where(inventory.inchikey14.isin(natural)|inventory.identity.isin(natural),
                                  'listed_in_natural_catalog','outside_natural_catalog')
    inventory['formula']=inventory.normalized_smiles.map(formula)
    inventory=inventory.loc[~inventory.formula.isin(used_formula)].sort_values('identity')
    inventory=inventory.sample(frac=1.,random_state=261212).drop_duplicates('formula')
    selected=inventory.groupby('stratum',sort=True).head(48).copy()
    if len(selected)!=96 or selected.stratum.nunique()!=2 or not selected.formula.is_unique:
        raise ValueError('Expected 48 previously unused formulas in each catalogue stratum')
    selected['molecule_id']=selected.identity.map(lambda k:'tims_'+sha256(k.encode()).hexdigest()[:16])
    selected=selected.set_index('molecule_id').sort_index()
    alias_list=set(selected.inchikey14)|set(selected.identity)
    check=keys.loc[keys.inchikey14.isin(alias_list)|keys.scorer_key.isin(alias_list),'identity_group']
    if set(check)&fitted:
        raise ValueError('An evaluation structural alias entered the fitted models')
    source['molecule_id']=source.identity.map(dict(zip(selected.identity,selected.index)))
    q=(source.dropna(subset=['molecule_id']).sort_values(['n_fragments','spectrum_id'],ascending=[False,True])
       .drop_duplicates('spectrum_id').groupby('molecule_id',sort=False).head(3).sort_values(['molecule_id','spectrum_id']))
    q=q[['molecule_id','spectrum_id','adduct','ionization_mode','precursor_mz','ms2_mzs','ms2_normalized_intensities']].copy()
    # Instrument provenance is reported for this exact sublibrary. The converted
    # file has no per-scan CE labels, so do not assign its two nominal energies.
    q['instrument_type']='Bruker timsTOF Pro 2'
    q['collision_energy_ev']=[[] for _ in range(len(q))]
    q.to_parquet(OUT/'queries.parquet',index=False)
    selected[['identity','inchikey14','normalized_smiles','formula','stratum']].to_parquet(OUT/'truth.parquet')
    (OUT/'excluded_keys.json').write_text(json.dumps(sorted(alias_list))+'\n',encoding='utf8')
    report=dict(source=LIBRARY,source_metadata='https://ccms-ucsd.github.io/GNPSDocumentation/gnpslibraries/',
                gnps_export_md5=json.loads((GNPS/'convert_report.json').read_bytes())['source_md5'],
                seed=261212,molecules=len(selected),spectra=len(q),unique_formulas=selected.formula.nunique(),
                eligible_formulas_by_stratum=inventory.stratum.value_counts().to_dict(),
                excluded_fitted_identity_groups=len(fitted),present_in_official_inventory=len(set(check)),
                panel_sha256=sha256('\n'.join(selected.index).encode()).hexdigest())
    (OUT/'panel.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Frozen ReFRAME',len(selected),len(q),report['eligible_formulas_by_stratum'],flush=True)
    return q


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    q=pd.read_parquet(OUT/'queries.parquet') if (OUT/'panel.json').exists() else freeze()
    if not (OUT/'anchors.json').exists():
        retrieve=import_module('115_validate_diagnostic_fingerprints')
        anchors=retrieve.retrieve_query('TargetMol',q,load_models(DATA/'diagnostic_fingerprints'))
        tmp=OUT/'anchors.partial'
        tmp.write_text(json.dumps(anchors)+'\n',encoding='utf8')
        tmp.replace(OUT/'anchors.json')
    print('Same-instrument catalogue rankings ready',q.molecule_id.nunique(),flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
