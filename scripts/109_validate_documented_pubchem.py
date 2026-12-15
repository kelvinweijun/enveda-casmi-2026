"""Assess independent spectrum and publication evidence across the complete PubChem mass windows."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import raw_key
from casmi.fingerprint_agreement import condition_predictions
from casmi.isomer_disagreement import donor_spectra
from casmi.pubchem_spectral_search import documented_search,shortlist
from casmi.scoring_identity import connectivity,scored_rank

full=import_module('105_validate_full_pubchem')
paired=import_module('106_validate_reference_margins').paired
ANNOTATIONS=full.DATA/'full_pubchem/external_annotations'
OUT=full.DATA/'full_pubchem/documented'


def rank():
    if not (ANNOTATIONS/'alignment.json').exists():
        raise ValueError('Annotation identity checks have not finished')
    query=pd.read_parquet(full.PANEL/'queries.parquet')
    projected=condition_predictions(query,full.DATA/'public_dec3/e112_code/model.pt')
    anchors=json.loads((full.PANEL/'rankings.json').read_bytes())['baseline']
    donor=donor_spectra(query)
    features=pd.read_parquet(full.PANEL/'catalogue_features.parquet')
    strong=features.loc[features.reference.ge(1.2)]
    strong=set(zip(strong.molecule_id,strong.smiles))
    decisions={}
    for mid,order in anchors.items():
        pool=pd.read_parquet(full.WINDOWS/(mid+'.parquet')).smiles.to_numpy()
        annotations=pd.read_parquet(ANNOTATIONS/(mid+'.parquet'))
        if len(annotations)!=len(pool):
            raise ValueError('Candidate and documentation lengths differ')
        pop=.12*np.minimum(annotations.lsid.to_numpy(float),np.log(201.)) + .30*np.minimum(
            annotations.lpmid.to_numpy(float),np.log(81.))
        arms={'baseline':order,'documentation_only':[s for s,_,_ in shortlist(pool,pop,25)]}
        key=[raw_key(s) for s in order]
        with np.load(full.OUT/(mid+'.npz'),allow_pickle=False) as cache:
            for channel,source in [('observed',mid),('donor',donor.get(mid))]:
                if source not in projected or channel not in cache:
                    arms[channel+'_search'],arms[channel+'_fusion']=[],order
                    continue
                arms[channel+'_search'],arms[channel+'_fusion']=documented_search(pool,annotations,cache[channel],
                    projected[source],order,key,(mid,order[0]) in strong)
        decisions[mid]=arms
    (OUT/'rankings.json').write_text(json.dumps(decisions)+'\n',encoding='utf8')
    return decisions


def grade(decisions):
    truth=pd.read_parquet(full.PANEL/'truth.parquet')
    smaller=pd.read_parquet(full.PANEL/'catalogue_membership.parquet')
    if set(truth.index)!=set(decisions):
        raise ValueError('Incomplete blind rankings')
    table=pd.DataFrame(index=truth.index)
    for mid,s in truth.normalized_smiles.items():
        for name,order in decisions[mid].items():
            table.at[mid,name]=scored_rank(order,s)
        annotation=pd.read_parquet(ANNOTATIONS/(mid+'.parquet'),columns=['inchikey14'])
        pool=pd.read_parquet(full.WINDOWS/(mid+'.parquet'),columns=['smiles'])
        possible=annotation.inchikey14.isin({raw_key(s),truth.at[mid,'identity']})
        table.at[mid,'present']=any(connectivity(v)==truth.at[mid,'identity'] for v in pool.loc[possible,'smiles'])
    spectral=pd.read_parquet(full.OUT/'grade.parquet')
    table['present']=table.present.eq(1)|spectral.confirmed_in_full|table.observed_search.gt(0)
    results={name:dict(paired(table.baseline,table[name]),
        new_over_all_smaller_catalogues=int((~smaller.expanded_pool & table[name].gt(0)).sum()))
        for name in ['baseline','documentation_only','observed_search','donor_search','observed_fusion','donor_fusion']}
    results['coverage']={'full':int(table.present.sum()),'union':int((table.present|smaller.expanded_pool).sum()),
                         'added_to_smaller':int((table.present & ~smaller.expanded_pool).sum())}
    table.to_parquet(OUT/'grade.parquet')
    (OUT/'report.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    grade(rank())
