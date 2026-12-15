"""Apply the same spectrum-swap policies without re-tuning to two training-present cohorts."""
from importlib import import_module
import pandas as pd
import json
import numpy as np
import torch
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

audit=import_module('231_spectrum_swap_audit')
fp=import_module('160_project_outside_pool')


def main():
    RDLogger.DisableLog('rdApp.*')
    fp.verify()
    dest=audit.OUT/'controls'
    dest.mkdir(exist_ok=True)
    sources=['prospective_natural_products','tims_reference_validation']
    q=pd.concat([pd.read_parquet(audit.D/s/'queries.parquet') for s in sources],ignore_index=True)
    order=json.loads((audit.D/'silver_dec14/availability/input.json').read_bytes())
    rows=[r for r in order if r['panel']=='mixed' and r['source'] in sources]
    assert len(rows)==211
    ids={r['mid'] for r in rows}
    q=q[q.molecule_id.isin(ids)]
    if not all((dest/'logits'/(k+'.npz')).exists() for k in ids):
        torch.set_num_threads(4)
        fp.project(q,dest/'logits')
    audit.OUT=dest
    audit.PATHS={k:k for k in sources}
    bits=np.load(audit.EXT/'fp_bits.npy')
    data=[]
    for r in rows:
        v=q[q.molecule_id==r['mid']]
        r['mass']=float(v.precursor_mz.median())
        r['mode']=tuple(sorted(set(v.adduct)))
        with np.load(dest/'logits'/(r['mid']+'.npz')) as f:
            z=f['views']
            n=int(f['n'])
            parts=.75*(z[:,:n].mean(axis=1)+z[:,n:].mean(axis=1))
            assert np.allclose(parts.mean(axis=0),f['z'],atol=1.e-4)
            data.append(parts)
    logits=np.stack(data)
    with threadpool_limits(limits=1):
        d=pd.DataFrame([record for i in range(len(rows)) for record in audit.comparisons(i,rows,logits,bits)])
    d.to_csv(dest/'pair_margins.csv',index=False)
    audit.evaluate(rows,d)


if __name__=='__main__':
    main()
