"""Test an early PubChem alternative on weak reference matches and a new MassBank panel."""
import argparse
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
from casmi.fingerprint_agreement import condition_predictions
from casmi.isomer_disagreement import donor_spectra
from casmi.pubchem_spectral_search import documentation_prior,search,shortlist,supported_second
from casmi.scoring_identity import scored_rank

DATA=ROOT/'analog_research'
OUT=DATA/'pubchem_confirmation'
catalog=import_module('86_validate_mass_catalog')
paired=import_module('106_validate_reference_margins').paired


def prepare():
    new=DATA/'massbank_external_panel'
    query=pd.read_parquet(new/'queries.parquet')
    truth=pd.read_parquet(new/'truth.parquet')
    labels=truth[['normalized_smiles','stratum']].rename(columns={'normalized_smiles':'answer'}).assign(panel='MassBank')
    queries=[query]
    answers={}
    old=pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet')
    for name,folder,scans,anchor in catalog.panels():
        modes=scans.groupby('molecule_id').ionization_mode.agg(lambda s:set(s)=={'positive'})
        mx=(pd.read_parquet(folder/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
            .groupby('molecule_id').library_max.max())
        eligible=sorted(modes.index[modes & mx.lt(.825)])
        # Freeze the sample with only reference strength and polarity available.
        selected=pd.Series(eligible).sample(n=min(16,len(eligible)),random_state=261205).tolist()
        remap={mid:name+'_'+mid for mid in selected}
        block=scans.loc[scans.molecule_id.isin(selected),query.columns].copy()
        block['molecule_id']=block.molecule_id.map(remap)
        queries.append(block)
        rows=old.loc[[name+'/'+mid for mid in selected],['answer','source']].rename(columns={'source':'stratum'}).assign(panel=name)
        rows.index=[remap[mid] for mid in selected]
        labels=pd.concat([labels,rows])
        answers.update({remap[m]:anchor[m] for m in selected})
    merged=pd.concat(queries,ignore_index=True)
    if labels.index.has_duplicates or set(merged.molecule_id)!=set(labels.index):
        raise ValueError('Invalid confirmation panel')
    merged['collision_energy_ev']=[values[np.isfinite(values)].tolist() for values in
        (np.asarray(v,dtype=float).reshape(-1) for v in merged.collision_energy_ev)]
    merged.to_parquet(OUT/'queries.parquet',index=False)
    labels.to_parquet(OUT/'truth.parquet')
    (OUT/'anchors.json').write_text(json.dumps(answers)+'\n',encoding='utf8')
    print('Blind queries',labels.panel.value_counts().to_dict(),flush=True)


def rank():
    if not (OUT/'annotations/alignment.json').is_file():
        raise ValueError('Missing annotation alignment check')
    q=pd.read_parquet(OUT/'queries.parquet')
    anchor=json.loads((OUT/'anchors.json').read_bytes())
    projected=condition_predictions(q,DATA/'public_dec3/e112_code/model.pt')
    # Keep unrelated research cohorts apart when constructing matched controls.
    donors={}
    for _,group in q.groupby(q.molecule_id.str.split('_').str[0]):
        donors.update(donor_spectra(group))
    predictions={}
    for ix,mid in enumerate(sorted(q.molecule_id.unique()),1):
        pool=pd.read_parquet(OUT/'windows'/(mid+'.parquet')).smiles.to_numpy()
        annotations=pd.read_parquet(OUT/'annotations'/(mid+'.parquet'))
        if len(pool)!=len(annotations):
            raise ValueError('Mismatched structure and annotation inventories')
        views={k:projected[key] for k,key in [('observed',mid),('donor',donors.get(mid))] if key in projected}
        _,scores=search(pool,views)
        prior=documentation_prior(annotations)
        ordered={'documentation':[s for s,_,_ in shortlist(pool,prior,25)]}
        for k in ('observed','donor'):
            spectral,documented=[],[]
            if k in scores and np.isfinite(scores[k]).any():
                raw=scores[k]
                ok=np.isfinite(raw)
                combined=(raw-np.median(raw[ok]))/max(.5,np.std(raw[ok]))+prior
                spectral=shortlist(pool,raw,25)
                documented=shortlist(pool,combined,25)
            ordered[k+'_spectrum']=[s for s,_,_ in spectral]
            ordered[k+'_documented']=[s for s,_,_ in documented]
            if mid in anchor:
                ordered[k+'_second']=supported_second(anchor[mid],spectral,documented)
        predictions[mid]=ordered
        if ix%15==0:
            print(ix,'confirmation windows scored',flush=True)
    (OUT/'rankings.json').write_text(json.dumps(predictions)+'\n',encoding='utf8')


def grade():
    truth=pd.read_parquet(OUT/'truth.parquet')
    anchors=json.loads((OUT/'anchors.json').read_bytes())
    pred=json.loads((OUT/'rankings.json').read_bytes())
    if set(pred)!=set(truth.index):
        raise ValueError('Incomplete frozen results')
    table=truth[['panel','stratum']].copy()
    for mid,s in truth.answer.items():
        for arm,values in pred[mid].items():
            table.at[mid,arm]=scored_rank(values,s)
        if mid in anchors:
            table.at[mid,'anchor']=scored_rank(anchors[mid],s)
    report={}
    for name,g in table.groupby('panel'):
        base=g.documentation if name=='MassBank' else g.anchor
        arms=['observed_documented','donor_documented','observed_spectrum','documentation'] if name=='MassBank' else ['observed_second','donor_second']
        report[name]={arm:paired(base,g[arm]) for arm in arms}
        print(name,{arm:(round(r['mrr'],5),round(r['delta'],5),r['wins'],r['losses']) for arm,r in report[name].items()},flush=True)
    table.to_parquet(OUT/'ranks.parquet')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','rank','grade','score'])
    arg=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    if arg.action=='prepare': prepare()
    if arg.action in ('rank','score'): rank()
    if arg.action in ('grade','score'): grade()
