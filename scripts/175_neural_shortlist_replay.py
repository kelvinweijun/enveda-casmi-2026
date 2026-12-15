"""CPU replay of the four neural members on independently acquired MS/MS spectra."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import json
import math
import sys
import textwrap

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
FP=DATA/'outside_pool'
ASSETS=DATA/'neural_replay'
OUT=ASSETS/'predictions'
NAMES=['v10','v9','cp','v11']
KNOWN=('prospective_natural_products','tims_reference_validation')


def inputs(known=False):
    if known:
        for name in KNOWN:
            q=pd.read_parquet(DATA/name/'queries.parquet')
            for mid,g in q.groupby('molecule_id'):
                yield name,mid,g
        return
    for label,folder in [('GNPS','external_structure_benchmark'),('MassBank','massbank_external_panel'),
                         ('confirmation','outside_pool/confirmation')]:
        q=pd.read_parquet(DATA/folder/'queries.parquet')
        for mid,g in q.groupby('molecule_id'):
            yield label,mid,g


def structures(label,mid,depth=12):
    if label in KNOWN:
        anchors=json.loads((DATA/label/'anchors.json').read_bytes())
        lookup={}
        for s in anchors[mid]['observed']:
            key=connectivity(s)
            if key and key not in lookup:
                lookup[key]=s
            if len(lookup)==depth:
                break
        return list(lookup),list(lookup.values())
    source=FP/'confirmation' if label=='confirmation' else FP
    order=json.loads((source/'balanced'/(mid+'.json')).read_bytes() if label!='confirmation'
                     else (source/'predictions'/(mid+'.json')).read_bytes())['parent'][:depth]
    frame=pd.read_parquet(source/'scores'/(mid+'.parquet'))
    main=frame[frame.origin.eq('pool')]
    picks=dict(zip(main.key,main.smiles))
    db=frame.loc[frame.origin.eq('database')].copy()
    db['S']=(db.fz-db.fz.mean())/(db.fz.std(ddof=0)+1.e-9)+.15*db.prior
    needed=set(order)-set(picks)
    for s in db.sort_values('S',ascending=False,kind='stable').smiles:
        if not needed:
            break
        k=connectivity(s)
        if k in needed:
            picks[k]=s
            needed.remove(k)
    if needed or len(set(order))!=len(order):
        raise ValueError('Missing or repeated structure for '+mid)
    return order,[picks[k] for k in order]


def context():
    import torch
    torch.set_num_threads(2)
    paths=[ASSETS/p for p in ('v11-isomercross','v10-fwdfrag','v7-xinst','v7-crossphys','v9-fwdfrag')]
    sys.path[0:0]=list(map(str,paths))
    import v6_phys_kit,v7_xinst_kit,v7_crossphys_kit,magma_v2_kit
    import v11_isomer_crossphys_kit,v10_fwdfrag_kit,v9_fwdfrag_kit
    v11,v10,xinst,cp,v9=paths
    return dict(_ig_torch=torch,_ig_math=math,_ig_Chem=Chem,_ig_np=np,_ig_dd=defaultdict,
                _v6k=v6_phys_kit,_mk=magma_v2_kit,_v7k=v7_xinst_kit,_v7c=v7_crossphys_kit,
                _v9k=v9_fwdfrag_kit,_v10k=v10_fwdfrag_kit,_v11k=v11_isomer_crossphys_kit,
                _audit={},_v10_ckpts=[v10/'final_v10_fwdfrag.pt',v10/'best_validation_v10_fwdfrag.pt'],
                _v9_hits=[v9/'final_v9_fwdfrag.pt'],_v7g_hits=[xinst/'v7_g_xinst_final/final_model.pt'],
                _cp_hits=[cp/'final_crossphys.pt'],_v11_ckpts=[(v11/'best_validation_v11_isomercross.pt',.60),
                                                             (v11/'final_v11_isomercross.pt',.40)])


def compute(tasks,depth=12,*,fixed=None,destination=None):
    RDLogger.DisableLog('rdApp.*')
    src=(ROOT/'tools/_e160_body.py').read_text(encoding='utf8')
    src=src[src.index('        _dev ='):src.index('        # 4. Virtual')]
    if sha256(src.encode()).hexdigest()!='45346a4c8fa809f5b59efffa3408b2e17a26b307aaa5ad33ec193349013e9ea2':
        raise ValueError('Unexpected scoring block')
    code=textwrap.dedent(src).replace('weights_only=False','weights_only=True')
    ns=context()
    qrows,slates,keys={},{},{}
    for label,mid,q in tasks:
        keys[mid],slates[mid]=structures(label,mid,depth) if fixed is None else fixed[mid]
        qrows[mid]=list(q.itertuples())
    ns.update(_top25_by_mid=slates,_qrows=qrows,_identify=lambda s:('',CalcMolFormula(Chem.MolFromSmiles(s))))
    exec(compile(code,'e160_replay','exec'),ns)
    for label,mid,q in tasks:
        smiles=slates[mid]
        scores={}
        for k in NAMES:
            d=ns['_'+k+'_out'].get(mid,{})
            scores[k]=[float(d[s]) if s in d and np.isfinite(d[s]) else None for s in smiles]
        item=dict(source=label,keys=keys[mid],smiles=smiles,scores=scores,
                  polarity=sorted(set(q.ionization_mode)),scans=len(q))
        folder=destination if destination is not None else (OUT if depth==12 else ASSETS/'full')
        path=folder/(mid+'.json')
        path.with_suffix('.partial').write_text(json.dumps(item,allow_nan=False)+'\n',encoding='utf8')
        path.with_suffix('.partial').replace(path)
    return ns['_audit']


def main():
    depth=25 if '--full' in sys.argv else 12
    folder=OUT if depth==12 else ASSETS/'full'
    folder.mkdir(exist_ok=True)
    tasks=[r for r in inputs('--known' in sys.argv) if not (folder/(r[1]+'.json')).exists()]
    if '--smoke' in sys.argv:
        print(compute([tasks[0],tasks[-1]],depth))
        return
    print(len(tasks),'remaining',flush=True)
    with ProcessPoolExecutor(max_workers=2) as workers:
        jobs=[workers.submit(compute,tasks[i:i+10],depth) for i in range(0,len(tasks),10)]
        for i,job in enumerate(as_completed(jobs),1):
            print(i,'of',len(jobs),job.result(),flush=True)


if __name__=='__main__':
    main()
