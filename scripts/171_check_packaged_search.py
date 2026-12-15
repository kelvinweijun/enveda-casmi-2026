"""Compare the actual embedded ranking code with the batch replay on four raw mass windows."""
from importlib import import_module
import ast
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from threadpoolctl import threadpool_limits

builder=import_module('169_build_balanced_search')
model=builder.model
window=model.window
from analog_research.outside_pool.code.casmi import chem


def check(joint=False):
    pack=builder.pack
    module=import_module('174_build_joint_slots') if joint else builder
    code=(module.DEST/'notebook.ipynb').read_bytes()
    inner=pack.unpack(json.loads(code))[2]
    worker=pack.value(''.join(inner['cells'][34]['source']),'V17_PATCH')
    nodes=[n for n in ast.parse(worker).body if isinstance(n,ast.FunctionDef)
           and n.name in ('probe_one','_window_bundle','balanced_scores','joint_ranking')]
    pool=set(pd.read_parquet(window.OUT/'pool_meta.parquet',columns=['key']).key)
    bits=np.load(window.OUT/'fp_bits.npy')
    state=dict(chem=chem,Chem=Chem,ecfp4=chem._fp_gens()['ecfp4'],raw_e=bits[bits<4096],
               sel_e=bits<4096,bits=bits,pool_keys=pool,ls=True,sm=True,lotus=True,syn=True,
               np=True,lotus_log=lambda x:np.log1p(x.astype(float)))
    ns=dict(np=np,time=time,PC_N1=5000,K=25,PPM=10.,_POP_LAM=.15,_POP_UNION=200,
            _SRC_BONUS=.5,_SRC_BITS=1,_NP_BONUS=1.,_LOTUS_W=.5,_SYN_W=.5,_W=state)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'embedded','exec'),ns)
    report=dict(notebook=pack.digest(code),results=[])
    sizes={p.stem:pq.ParquetFile(p).metadata.num_rows for p in (window.OUT/'priors').glob('ext_*.parquet')}
    masses={m:v for _,m,v in window.inputs()}
    for size in (500,1300,3800,17000):
        mid=min(sizes,key=lambda k:abs(sizes[k]-size))
        raw=pd.read_parquet(window.DATA/'full_pubchem/external'/(mid+'.parquet'))
        ann=pd.read_parquet(window.OUT/'priors'/(mid+'.parquet'))
        store=dict(name='tier',mass=raw.mass.to_numpy(),buf=np.frombuffer(''.join(raw.smiles).encode('ascii'),np.uint8),
                   off=np.cumsum([0,*raw.smiles.str.len()]),ls=ann.lsid.to_numpy(),lp=ann.lpmid.to_numpy(),
                   np=ann['np'].to_numpy(),lotus=ann.lotus_refs.to_numpy(),sm=ann.src_mask.to_numpy(),
                   syn=ann.syn.to_numpy())
        state['pc_stores']=[store]
        with np.load(window.OUT/'logits'/(mid+'.npz')) as cache:
            n=int(cache['n'])
            v=cache['views']
            x=.75*(v[:,:n].mean(1)+v[:,n:].mean(1))
        frame=pd.read_parquet(window.SCORES/(mid+'.parquet'))
        main=frame[frame.origin.eq('pool')].sort_values('fz',ascending=False,kind='stable')
        extra=(main.key.tolist(),main.fz.tolist()) if joint else x
        _,smiles,scores,keys,diag=ns['probe_one']((mid,masses[mid],x.mean(0),extra))
        base=pd.DataFrame(dict(candidate_key=main.key.drop_duplicates().tolist()[:25],lib_max=0.))
        external=pd.DataFrame([dict(identity=k,S=s,pop=diag['promotion_evidence'][k]['pop'],
                                    fpnet_score=diag['promotion_evidence'][k]['raw_fz']) for k,s in zip(keys,scores)])
        order=model.replay.gate.merge(base,external,main.fz.max(),diag['fz_top'],'control') if len(base) else keys
        expected=json.loads((model.DEST/(mid+'.json')).read_bytes())['equal']
        if joint:
            order=[k for k,_ in diag['joint']]
            if any(bool(s)!=(k not in pool) for k,s in diag['joint']):
                raise ValueError('Worker mislabeled pool membership')
            expected=json.loads((model.joint.DEST/(mid+'.json')).read_bytes())['combined']
        row=dict(mid=mid,candidates=len(raw),chosen=len(order),same=order==expected,
                 first_match=order[:1]==expected[:1],matched_slots=sum(a==b for a,b in zip(order,expected)))
        report['results'].append(row)
        print(row,flush=True)
    out=module.validation.OUT if joint else model.DEST
    (out/'packaged_windows.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    if not all(r['same'] for r in report['results']):
        raise ValueError('Investigate discrepancies between worker and batched scores')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=1):
        check('--joint' in sys.argv)
