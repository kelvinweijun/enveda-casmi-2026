"""Fit only on the 104 earlier external molecules. Keep later measurements out of training."""
from importlib import import_module
import json

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.optimize import minimize
from scipy.special import logsumexp

bench=import_module('176_validate_neural_decisions')
project=bench.project
from casmi.neural_likelihood import shortlist_features,choice_order

OUT=project.ASSETS/'conditional_choice'
FOLDERS={'GNPS':'external_structure_benchmark','MassBank':'massbank_external_panel',
         'confirmation':'outside_pool/confirmation',**{s:s for s in project.KNOWN}}


def load(label):
    truth=pd.read_parquet(project.DATA/FOLDERS[label]/'truth.parquet')
    for mid,answer in truth.identity.items():
        path=project.OUT/(mid+'.json')
        if not path.exists():
            continue
        r=json.loads(path.read_bytes())
        if label!=r['source']:
            raise ValueError('Source mismatch')
        values=np.asarray([r['scores'][k] for k in project.NAMES],float).T
        formulas=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in r['smiles']]
        index=r['keys'].index(answer) if answer in r['keys'] else -1
        yield mid,answer,index,shortlist_features(values,formulas) if len(values) else None


def fit(data):
    examples=[(idx,feats[0],feats[1]) for _,_,idx,feats in data if idx>=0 and feats is not None and feats[1][idx]]
    center=np.array([1.,.45,.12,.12,.12,.12,.12,.12,.10,0.,0.])
    penalty=np.array([4.,6.,12.,12.,12.,12.,12.,12.,15.,18.,18.])
    def loss(w):
        obj=.5*np.sum(penalty*(w-center)**2)
        grad=penalty*(w-center)
        for idx,f,mask in examples:
            logits=f@w
            den=logsumexp(logits[mask])
            obj+=den-logits[idx]
            grad+=np.exp(logits[mask]-den)@f[mask]-f[idx]
        return obj,grad
    result=minimize(loss,center,method='L-BFGS-B',jac=True,bounds=[(.6,3.),(.25,3.)]+[(0.,1.)]*9)
    if not result.success:
        raise ValueError(result.message)
    return result.x,len(examples)


def grade(records,weights,label):
    rows=[]
    for mid,answer,idx,features in records:
        row=dict(mid=mid,identity=answer,source=label,parent=idx+1)
        for k,t,tail in [('swap',0.,False),('guarded',1.,False),('full',0.,True),('tail',np.inf,True),
                         ('guarded_tail',1.,True),('shuffled',1.,True)]:
            row[k]=idx+1
            row[k+'_edit']=0
            if features is not None:
                x,valid=features
                if k=='shuffled':
                    x=x.copy()
                    x[1:,2:]=x[1:,2:][::-1]
                order=choice_order((x,valid),weights,t,tail)
                assert sorted(order)==list(range(len(valid)))
                row[k]=order.index(idx)+1 if idx>=0 else 0
                row[k+'_edit']=int(order[0]!=0)
        rows.append(row)
    return rows


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    data={s:list(load(s)) for s in FOLDERS}
    if len(data['GNPS'])+len(data['MassBank'])!=104:
        raise ValueError('Development scoring has not finished')
    licenses=pd.read_parquet(project.DATA/FOLDERS['MassBank']/'truth.parquet').license
    mb_train=[r for r in data['MassBank'] if licenses[r[0]]=='CC BY']
    train=data['GNPS']+mb_train
    keys={r[1] for r in train}
    assert not keys.intersection(r[1] for r in data['confirmation'])
    weights,n=fit(train)
    blob=dict(weights=weights.tolist(),training_lists=n,development=sorted(keys))
    target=OUT/'model.json'
    if target.exists() and not np.allclose(json.loads(target.read_bytes())['weights'],weights):
        raise ValueError('Previously frozen model changed')
    target.write_text(json.dumps(blob,indent=2)+'\n',encoding='utf8')
    print('Fit',n,'lists',weights.round(3),flush=True)
    rows=[]
    for label,records in data.items():
        w=weights
        if label in ('GNPS','MassBank'):
            w,_=fit(data['GNPS'] if label=='MassBank' else mb_train)
        rows+=grade(records,w,label)
    df=pd.DataFrame(rows)
    report={}
    for label,g in [*df.groupby('source'),('source_held_out',df[df.source.isin(['GNPS','MassBank'])])]:
        metrics={}
        for k in ('swap','guarded','full','tail','guarded_tail','shuffled'):
            metrics[k]=dict(**bench.paired(g.parent,g[k]),swaps=int(g[k+'_edit'].sum()))
        report[label]=metrics
        print(label,len(g),[(k,round(v['delta'],4),v['wins'],v['losses'],v['swaps']) for k,v in metrics.items()])
    if len(df)==374:
        df.to_parquet(OUT/'decisions.parquet',index=False)
        (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    else:
        print('Pending lists',374-len(df))


if __name__=='__main__':
    main()
