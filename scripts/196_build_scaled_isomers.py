"""Verify the two sealed notebook stages together and test them under mixed-source anchors."""
from importlib import import_module
from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np
import pandas as pd
from rdkit import RDLogger

study=import_module('195_test_iter17_transfer')
val=study.val
ROOT=val.replay.ROOT
DATA=val.replay.SOURCE


def verified(folder,experiment):
    raw=(ROOT/folder/'notebook.ipynb').read_bytes()
    proof=json.loads((DATA/experiment/'scoring/commit.json').read_bytes())
    assert proof['version']==1 and hashlib.sha256(raw).hexdigest()==proof['sha256']
    meta=json.loads((ROOT/folder/'kernel-metadata.json').read_bytes())
    assert meta['is_private'] and not meta['enable_internet']
    return json.loads(raw),meta


def replay(namespace):
    data=study.inventory()
    records=[]
    previous=pd.read_csv(study.OUT/'ranks.csv').set_index(['mid','policy'])
    for name,items in data.items():
        for mid,(row,keys) in items.items():
            policy='fused'
            orders,forms,_,_=study.permutations(row,policy)
            seq=[row['smiles'][j] for j in orders['scaled']]
            lookup=dict(zip(row['smiles'],keys))
            record=previous.loc[(mid,policy)]
            records.append((name,mid,seq,lookup,dict(zip(row['smiles'],forms)),record))
    assert len(records)==369 and len({r[1] for r in records})==len(records)
    def trial(batch,mode):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            before=pd.DataFrame([dict(molecule_id=m,smiles=';'.join(seq)) for _,m,seq,*_ in batch])
            before.to_csv(work/'submission.csv',index=False)
            info=namespace['apply_genus'](work,DATA/'lotus_structure_genus.parquet')
            after=pd.read_csv(work/'submission.csv',keep_default_na=False,dtype=str)
            assert before.molecule_id.equals(after.molecule_id)
            out=[]
            for i,(name,mid,seq,look,formula,prior) in enumerate(batch):
                changed=after.smiles.iat[i].split(';')
                assert sorted(changed)==sorted(seq) and seq[0]==changed[0] and changed[8:]==seq[8:]
                assert [formula[x] for x in seq]==[formula[x] for x in changed]
                def rank(order):
                    return next((j for j,s in enumerate(order,1) if look[s]==prior.identity),0)
                assert rank(seq)==prior.scaled
                if mode=='single':
                    assert rank(changed)==prior.scaled_genus
                out.append(dict(mid=mid,source=name,base=prior.base,scaled=rank(seq),combined=rank(changed),
                                edited=changed!=seq))
            df=pd.DataFrame(out)
            assert info['changed']==df.edited.sum()
            info['vs_scaled']=val.paired(df.scaled,df.combined)
            info['vs_base']=val.paired(df.base,df.combined)
            return info,df
    reports={}
    for name in data:
        reports[name],_=trial([r for r in records if r[0]==name],'single')
    reports['mixed'],df=trial(records,'mixed')
    for name,g in df.groupby('source'):
        r=val.paired(g.scaled,g.combined)
        print(name,len(g),int(g.edited.sum()),r['wins'],r['losses'],round(r['delta'],6))
    print('Mixed-source test',reports['mixed'])
    return reports,df


def main():
    RDLogger.DisableLog('rdApp.*')
    nb,meta=verified('kaggle_iter17_scaled','scaled')
    genus,other=verified('kaggle_iter17_isomer','isomer')
    for key in ('dataset_sources','competition_sources','model_sources','kernel_sources'):
        assert meta[key]==other[key]
    cell=genus['cells'][-2]
    src=''.join(cell['source'])
    code=''.join(nb['cells'][-2]['source'])
    assert 'NEON17_W_LOG = 0.87' in code and 'def apply_genus' in src
    assert code.replace('NEON17_W_LOG = 0.87  # Calibrated on 91 external lists','NEON17_W_LOG = 0.31')==''.join(genus['cells'][-3]['source'])
    ns={}
    exec(compile(src.split('try:\n    _isowork=')[0],'isomer','exec'),ns)
    reports,df=replay(ns)
    nb['cells'].insert(-1,cell)
    meta.update(id='varianceofx/casmi26-iter17-scaled-isomers',title='CASMI26 Iter17 Scaled Isomers')
    nb['cells'][-4]['source'].append('\n\nAfter fusion, the final isomer stage uses LOTUS support from distinct other leaders. It keeps every formula position and the first guess fixed.')
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw)<1048576
    dest=ROOT/'kaggle_iter17_scaled_isomers'
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_bytes(raw)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    path=DATA/'scaled_isomers'
    path.mkdir(exist_ok=True)
    df.to_csv(path/'mixed.csv',index=False)
    result=dict(entry_sha256=hashlib.sha256(raw).hexdigest(),checks=reports)
    (path/'packaged_replay.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
