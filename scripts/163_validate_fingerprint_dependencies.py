"""Evaluate duplicate fingerprint downweighting with fixed lists and paired controls."""
from importlib import import_module
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.fingerprint_dependencies import choose_order,split_scores

base=import_module('160_project_outside_pool')
OUT=base.OUT/'dependencies'
paired=import_module('106_validate_reference_margins').paired


def evaluate(name,records,bits):
    from analog_research.outside_pool.code.casmi import chem
    rows=[]
    for mid,smiles,rank,confidence,logits in records:
        raw=[chem.raw_fingerprint(s) if s else None for s in smiles]
        valid=[i for i,x in enumerate(raw) if x is not None]
        if not valid:
            raise ValueError('No usable candidate for '+mid)
        matrix=np.stack([raw[i][bits] for i in valid])
        scores,n=split_scores(matrix,logits)
        proposals=choose_order(scores)
        row=dict(molecule=mid,parent=rank,partitions=n,variable_bits=int(np.any(matrix!=matrix[:1],axis=0).sum()),
                 valid=len(valid),protected=confidence>=.9)
        for key,order in proposals.items():
            ranked=list(range(len(smiles)))
            if not row['protected'] and valid[0]==0:
                for j,i in enumerate(valid):
                    ranked[i]=valid[order[j]]
            row[key]=ranked.index(rank-1)+1 if rank else 0
            row[key+'_changed']=ranked!=list(range(len(smiles)))
        rows.append(row)
    frame=pd.DataFrame(rows).set_index('molecule')
    frame.to_parquet(OUT/(name+'.parquet'))
    results={k:dict(paired(frame.parent,frame[k]),changed=int(frame[k+'_changed'].sum())) for k in proposals}
    for arm in ('sqrt','linear','permuted'):
        results[arm+'_vs_raw']=paired(frame.raw,frame[arm])
    results['n_variable']=int(frame.variable_bits.sum())
    results['n_partitions']=int(frame.partitions.sum())
    print(name,len(frame),{k:round(results[k]['delta'],5) for k in
                           ('raw','sqrt_vs_raw','linear_vs_raw','permuted_vs_raw','sqrt_tail','corroborated','control')},flush=True)
    return results


def main():
    base.verify()
    OUT.mkdir(exist_ok=True)
    pool=pd.read_parquet(base.OUT/'pool_meta.parquet',columns=['key','smiles'])
    bykey=dict(zip(pool.key,pool.smiles))
    native=json.loads((base.DATA/'conditional_search/native_none.json').read_bytes())
    bits=np.load(base.OUT/'fp_bits.npy')
    report={}
    with np.load(ROOT/'tools/_panel/panel_logits.npz') as panel:
        fold=dict(zip(panel['keys'],panel['fold0']))
    for name in ('reference_in_other_libraries','structure_in_pool_no_reference'):
        records=[]
        for row in native:
            if row['domain']!=name:
                continue
            mid=row['molecule']
            order=row['channels']['parent']
            rank=next((i for i,k in enumerate(order,1) if k in row['truth']),0)
            records.append((mid,[bykey.get(k) for k in order],rank,row['library_max'],fold[mid]))
        report[name]=evaluate(name,records,bits)
    for name,folder in [('GNPS','external_structure_benchmark'),('MassBank','massbank_external_panel')]:
        truth=pd.read_parquet(base.DATA/folder/'truth.parquet')
        path=base.DATA/('full_pubchem/documented' if name=='GNPS' else 'pubchem_confirmation')
        orders=json.loads((path/'rankings.json').read_bytes())
        candidates=json.loads((base.DATA/'conditional_search/external_development.json').read_bytes())
        positions={r['molecule']:r for r in candidates if r['domain']==name}
        records=[]
        for mid in truth.index:
            order=orders[mid]['observed_search' if name=='GNPS' else 'observed_documented'][:25]
            keys=positions[mid]['channels']['library']
            rank=next((i for i,k in enumerate(keys,1) if k in positions[mid]['truth']),0)
            if not order:
                continue
            with np.load(base.OUT/'logits'/(mid+'.npz')) as log:
                records.append((mid,order,rank,0.,log['z']))
        report[name]=evaluate(name,records,bits)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=1):
        main()
