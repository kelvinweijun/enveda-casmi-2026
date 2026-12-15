"""Fit shrinkage on earlier external lists, then test once on separate confirmation sources."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

replay=import_module('191_replay_iter17')
post=import_module('178_compare_post_neural')
from casmi.iter17_agreement import family_features,propose

OUT=replay.OUT
paired=import_module('106_validate_reference_margins').paired
EXPECTED=['em_fpformer','specconv','cross_attn','isoset_crossattn','molgraph_2d','atompeak_bridge',
          'fragdiff_emformer','fragdiff_bridge','v10','v9','cp','v11']


def rows():
    raw=json.loads((OUT/'GNPS_MassBank_confirmation/outputs.json').read_bytes())
    labels={s:pd.read_parquet(replay.DATA/f/'truth.parquet') for s,f in replay.FOLDERS.items()}
    for mid,r in raw.items():
        record=json.loads((replay.DATA/'neural_replay/full'/(mid+'.json')).read_bytes())
        name=record['source']
        y=labels[name].loc[mid]
        assert record['smiles']==r['smiles']
        x=np.asarray(r['scores'])
        if r['names']!=EXPECTED or x.shape[1]!=12:
            continue
        keys=record['keys']
        formulas=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in record['smiles']]
        stage='confirmation' if name=='confirmation' else ('extra' if name=='MassBank' and y.license!='CC BY' else 'fit')
        for policy in ('c2','fused'):
            idx=post.incumbent(x[:,8:],formulas,policy)
            mat=x[idx]
            sig=np.asarray(r['signal'])[idx]
            pos=next((j for j,k in enumerate(idx) if keys[k]==y.identity),-1)
            yield mid,stage,name,policy,pos,mat,sig


def learn(data):
    examples=[(y,family_features(x,s)) for _,stage,_,_,y,x,s in data if stage=='fit' and y>=0]
    center=np.array([.31,0.,0.,0.,0.,0.,0.])
    penalty=np.array([12.,22.,22.,22.,22.,22.,8.])
    def objective(w):
        total=.5*np.sum(penalty*(w-center)**2)
        grad=penalty*(w-center)
        for y,f in examples:
            u=-np.log1p(np.arange(len(f)))+f@w
            logden=logsumexp(u)
            total+=.5*(logden-u[y])
            grad+=.5*(np.exp(u-logden)@f-f[y])
        return total,grad
    fit=minimize(objective,center,jac=True,bounds=[(0.,1.)]*len(center),method='L-BFGS-B')
    assert fit.success
    return fit.x,len(examples)//2


def evaluate(data,w):
    table=[]
    for mid,stage,name,policy,y,x,s in data:
        row=dict(mid=mid,stage=stage,source=name,policy=policy,original=y+1)
        for mode in ('control','family','tail','residual'):
            order=propose(x,s,w,mode)
            assert sorted(order)==list(range(len(x))) and (mode=='family' or order[0]==0)
            if mode=='control':
                control=order
            row[mode]=order.index(y)+1 if y>=0 else 0
            row[mode+'_edit']=order!=control
        table.append(row)
    return pd.DataFrame(table)


def main():
    RDLogger.DisableLog('rdApp.*')
    data=list(rows())
    assert len(data)==316 and len({r[0] for r in data if r[1]=='confirmation'})==54
    w,n=learn(data)
    print('fit hits',n,'weights',w.round(4))
    table=evaluate(data,w)
    table.to_csv(OUT/'agreement.csv',index=False)
    report=dict(weights=w.tolist(),hits=n)
    for (policy,stage),g in table.groupby(['policy','stage']):
        outcomes=dict(control=paired(g.original,g.control))
        print(policy,stage,len(g),'MRR',round(outcomes['control']['base_mrr'],5),'->',round(outcomes['control']['mrr'],5))
        for mode in ('family','tail','residual'):
            r=paired(g.control,g[mode])
            r['edits']=int(g[mode+'_edit'].sum())
            print(mode,r['edits'],r['wins'],r['losses'],round(r['delta'],5),np.round(r['ci95'],5))
            outcomes[mode]=r
        report[policy+'_'+stage]=outcomes
    (OUT/'agreement.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
