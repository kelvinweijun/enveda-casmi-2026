"""Score in-pool and outside structures together before reserving a few later positions."""
from importlib import import_module
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

vote=import_module('153_build_agreed_tail_entry')
pack=vote.pack
validation=import_module('173_validate_joint_slots')
from casmi.joint_slots import joint_slots

DEST=pack.ROOT/'kaggle_joint_slots_531'
SLUG='varianceofx/casmi26-joint-slots-531'


def joint_ranking(fz,pop,idx,smis,key,internal,pool_keys):
    joined=np.r_[fz,np.asarray(internal[1],float)]
    s=(joined-joined.mean())/max(joined.std(),1.e-8)
    s[:len(fz)]+=.15*np.asarray(pop,float)
    result=[]
    seen=set()
    for j in np.argsort(-s,kind='stable'):
        if j<len(fz):
            identity=key(int(j))
            smile=smis[idx[j]]
        else:
            identity=internal[0][j-len(fz)]
            smile=''
        if not identity or identity in seen:
            continue
        seen.add(identity)
        result.append([identity,smile if identity not in pool_keys else ''])
        if len(result)==25:
            break
    return result


def patch(source):
    runner=pack.value(source,'RUNNER')
    worker=pack.value(source,'V17_PATCH')
    replace=pack.replace_once
    runner=replace(runner,"columns=['mass']).mass.values.astype(np.float64)",
                   "columns=['mass','key'])\n    pool_names=pmass.key.tolist()\n    pmass=pmass.mass.values.astype(np.float64)")
    runner=replace(runner,"best = float((F @ z.astype(np.float64)).max())",
                   "pool_scores=F @ z.astype(np.float64)\n            best=float(pool_scores.max())")
    runner=replace(runner,"tasks.append((mid, target, z))",
                   "tasks.append((mid, target, z, (pool_names[a:b],pool_scores.tolist()) if b>a else ([],[])))")
    runner=replace(runner,' **extra[mid])'," joint=d.get('joint',[]), **extra[mid])")
    worker=replace(worker,'mid, target, z = task','mid, target, z, internal = task')
    anchor='    sc = zf + _lam * pop[idx]'
    worker=replace(worker,anchor,anchor+"\n    diag['joint']=joint_ranking(fz,pop[idx],idx,smis,key,internal,_W['pool_keys'])")
    worker+='\n'+inspect.getsource(joint_ranking)
    for piece in (worker,runner):
        compile(piece,'joint','exec')
    return pack.set_value(pack.set_value(source,'V17_PATCH',worker),'RUNNER',runner)


def apply_slots(work,libmax,raw):
    df=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    audit=dict(molecules=len(df),searched=0,eligible=0,changed=0,changed_first_two=0,added=0)
    for i,mid in enumerate(df.molecule_id):
        candidates=raw.get(mid,{}).get('joint',[])
        if not candidates:
            continue
        audit['searched']+=1
        parent=df.at[i,'smiles'].split(';')
        if len(parent)<3 or not float(libmax.get(mid,1.))<.90:
            continue
        audit['eligible']+=1
        keys=[connectivity(s) for s in parent]
        if not all(keys) or len(set(keys))!=len(keys):
            continue
        joint=[]
        external={}
        for k,s in candidates:
            # An empty SMILES marks a reserved position occupied by an in-pool structure.
            identity=connectivity(s) if s else k
            if identity and identity not in joint:
                joint.append(identity)
                if s:
                    external[identity]=s
        result=joint_slots(keys,joint,external,libmax[mid],'sparse')
        if result!=keys:
            audit['changed']+=1
            audit['changed_first_two']+=int(result[:2]!=keys[:2])
            audit['added']+=len(set(result)-set(keys))
            if result[:2]!=keys[:2] or len(result)>25 or len(result)!=len(set(result)):
                raise ValueError('Protected guesses changed or duplicates were added')
            external.update(zip(keys,parent))
            df.at[i,'smiles']=';'.join(external[k] for k in result)
    if audit['changed']:
        tmp=work/'joint.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    (work/'joint_slots_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def verify(prior,rebuilt):
    source=''.join(rebuilt['cells'][34]['source'])
    worker=pack.value(source,'V17_PATCH')
    if inspect.getsource(joint_ranking) not in worker:
        raise ValueError('Joint scorer missing')
    names=['A','B','C']
    x=joint_ranking(np.asarray([11.,8.,1.]),[0.,0.,0.],[0,1,2],names,lambda j:names[j],
                    (['D','B'],[12.,10.]),{'D','B'})
    if x!=[['D',''],['A','A'],['B',''],['C','C']]:
        raise ValueError('Unexpected cross-pool ordering')
    fixture=pack.replace_once(worker,'mid, target, z, internal = task','mid, target, z = task; internal=([],[])')
    _,audit=pack.fixture(fixture,extra_functions=('joint_ranking',))
    if audit['joint']!=[['CO',''],['CCO','CCO'],['CCN','CCN']]:
        raise ValueError('Joint ranking did not preserve pool identity')


def main():
    pack.build_entry({34:patch},verify,DEST,SLUG,'CASMI26 Joint Slots 531')
    path=DEST/'notebook.ipynb'
    nb=json.loads(path.read_bytes())
    code=vote.final_cell()
    code=(code[:code.index('def agreed_tail(')]+inspect.getsource(joint_slots)+'\n'+inspect.getsource(apply_slots)
          +'\n'+code[code.index('_avwork=Path(ROOT)'):].replace('apply_votes(','apply_slots(')
          .replace('Agreed database candidates','Joint search'))
    nb['cells'].append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=code.splitlines(keepends=True)))
    blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(blob)>=1048576:
        raise ValueError('Oversized notebook')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        cell='C;CC;CCC;CCCC;CCCCC;CCCCCC;CCCCCCC;CCCCCCCC'
        ids=['weak','strong','none','unscored']
        pd.DataFrame(dict(molecule_id=ids,smiles=[cell]*4)).to_csv(root/'submission.csv',index=False)
        raw={mid:dict(joint=[['a','CO'],['b','CN'],['c','']]) for mid in ids[:3]}
        (root/'pc_lists.json').write_text(json.dumps(raw),encoding='utf8')
        exec(compile(''.join(json.loads(blob)['cells'][-1]['source']),'slots','exec'),
             {'ROOT':root,'IS_RERUN':True,'LIB_MAX':dict(weak=.3,strong=.90,unscored=.4)})
        if pd.read_csv(root/'submission.csv').smiles.tolist()!=[
                'C;CC;CO;CCC;CCCC;CN;CCCCC;CCCCCC;CCCCCCC;CCCCCCCC',cell,cell,cell]:
            raise ValueError('Postprocessing fixture failed')
        audit=json.loads((root/'joint_slots_audit.json').read_bytes())
    path.write_bytes(blob)
    audit.update(entry_sha256=pack.digest(blob),parent_sha256=pack.PARENT_SHA)
    (validation.OUT/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
