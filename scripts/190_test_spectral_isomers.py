"""Replay observed fragment/loss similarities and mass-stratified random controls."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

replay=import_module('118_validate_mass_calibration')
post=import_module('178_compare_post_neural')
from casmi.spectral_isomers import spectral_kernel,structure_kernel,support,rerank_isomers

OUT=replay.DATA/'silver_dec13/spectral'
MODES=('weak','guarded','lead')


def panels():
    ranks=pd.read_parquet(replay.DATA/'catalogue_engine_replay/confirmed.parquet')
    for name,q,parent,y in replay.panels():
        if name in ('GNPS','MassBank'):
            continue
        ids=list(y.index)
        yield name,q,ids,[parent[m][:8] for m in ids],[int(ranks.at[name+'/'+m,'parent_rank']) for m in ids]
    for name,folder in post.fit.FOLDERS.items():
        d=replay.DATA/folder
        q=pd.read_parquet(d/'queries.parquet')
        truth=pd.read_parquet(d/'truth.parquet')
        ids,lists,ranks=[],[],[]
        for mid,key in truth.identity.items():
            path=post.fit.project.OUT/(mid+'.json')
            if not path.exists():
                continue
            r=json.loads(path.read_bytes())
            x=np.asarray([r['scores'][k] for k in post.fit.project.NAMES],float).T
            order=post.incumbent(x,None,'fused')[:8]
            ids.append(mid)
            lists.append([r['smiles'][i] for i in order])
            ranks.append(next((j for j,i in enumerate(order,1) if r['keys'][i]==key),0))
        yield name,q,ids,lists,ranks


def evaluate(name,q,ids,lists,ranks):
    K=spectral_kernel(q,ids)
    assert np.allclose(K,K.T) and not K.diagonal().any()
    features=structure_kernel(lists)
    base=pd.Series(ranks)
    result={}
    def score(mat):
        evidence=support(mat,features)
        for mode in MODES:
            changed=0
            after=[]
            for (form,_),v,r in zip(features,evidence,ranks):
                order=rerank_isomers(form,v,mode)
                assert sorted(order)==list(range(len(form))) and [form[j] for j in order]==form
                assert mode=='lead' or not order or order[0]==0
                changed+=int(order!=list(range(len(form))))
                after.append(order.index(r-1)+1 if 0<r<=len(order) else r)
            yield mode,changed,pd.Series(after)
    table=pd.DataFrame(dict(mid=ids,base=ranks))
    for mode,changed,after in score(K):
        result[mode]=dict(replay.paired(base,after),changed=changed)
        table[mode]=after
    table.to_csv(OUT/(name+'.csv'),index=False)
    groups=np.array_split(np.argsort(q.groupby('molecule_id').precursor_mz.median().reindex(ids).to_numpy()),max(1,len(ids)//15))
    rng=np.random.default_rng(13012)
    null={mode:[] for mode in MODES}
    for _ in range(99):
        perm=np.arange(len(ids))
        for group in groups:
            perm[group]=rng.permutation(group)
        for mode,_,after in score(K[perm][:,perm]):
            null[mode].append(float((1/after.replace(0,np.inf)-1/base.replace(0,np.inf)).mean()))
    for mode,r in result.items():
        r['null95']=np.quantile(null[mode],[.025,.975]).tolist()
        print(name,mode,r['changed'],r['wins'],r['losses'],round(r['delta'],5),np.round(r['null95'],5),flush=True)
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    result={}
    for args in panels():
        result[args[0]]=evaluate(*args)
        (OUT/'results.json').write_text(json.dumps(result,indent=2))
