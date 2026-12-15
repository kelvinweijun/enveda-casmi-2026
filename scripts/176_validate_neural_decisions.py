"""Evaluate same-formula and cross-formula changes, preserving the full candidate inventory."""
from importlib import import_module
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

project=import_module('175_neural_shortlist_replay')
from casmi.differential_neural import move_guess,neural_proposals

def paired(before,after):
    x=1/before.replace(0,np.inf).to_numpy(float)
    y=1/after.replace(0,np.inf).to_numpy(float)
    d=y-x
    draws=np.random.default_rng(261213).choice(d,(5000,len(d))).mean(1)
    return dict(n=len(d),base_mrr=float(x.mean()),mrr=float(y.mean()),delta=float(d.mean()),
                wins=int((d>0).sum()),losses=int((d<0).sum()),top1=int((y==1).sum()),
                ci95=np.quantile(draws,[.025,.975]).tolist())


def evaluate(item,answer):
    keys=item['keys']
    def rank(order):
        return order.index(answer)+1 if answer in order else 0
    formulas=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in item['smiles']]
    values=np.asarray([item['scores'][k] for k in project.NAMES],float).T
    methods=neural_proposals(keys,values,formulas)
    row=dict(parent=rank(keys),mode='+'.join(item['polarity']),source=item['source'],
             scored=int(np.isfinite(values).all(axis=1).sum()),candidates=len(keys))
    for name,index in methods.items():
        changed=move_guess(keys,index)
        assert sorted(changed)==sorted(keys)
        row[name]=rank(changed)
        row[name+'_edit']=int(index!=0)
        row[name+'_position']=index
        row[name+'_second']=rank(move_guess(keys,index,2))
        row[name+'_second_edit']=int(index>1)
    return row


def main():
    RDLogger.DisableLog('rdApp.*')
    rows=[]
    labels={'GNPS':'external_structure_benchmark','MassBank':'massbank_external_panel',
            'confirmation':'outside_pool/confirmation',**{s:s for s in project.KNOWN}}
    for source,folder in labels.items():
        if '--development' in sys.argv and source!='GNPS':
            continue
        t=pd.read_parquet(project.DATA/folder/'truth.parquet')
        for mid,answer in t.identity.items():
            path=project.OUT/(mid+'.json')
            if not path.exists():
                continue
            item=json.loads(path.read_bytes())
            assert item['source']==source
            rows.append(dict(mid=mid,**evaluate(item,answer)))
    df=pd.DataFrame(rows)
    external=df[~df.source.isin(project.KNOWN)]
    report={}
    for label,g in [*df.groupby('source'),('unseen',external),*external.groupby('mode')]:
        if g.empty:
            continue
        metrics={}
        for column in df:
            if not column.endswith('_edit'):
                continue
            arm=column[:-5]
            metrics[arm]=dict(**paired(g.parent,g[arm]),edits=int(g[column].sum()))
        report[label]=metrics
        print(label,len(g),int(g.scored.sum()),'of',int(g.candidates.sum()),'scores',
              [(k,round(v['delta'],4),v['wins'],v['losses'],v['edits']) for k,v in metrics.items()
               if not k.endswith('_second')])
    if len(df)==374:
        df.to_parquet(project.ASSETS/'decisions.parquet',index=False)
        (project.ASSETS/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    else:
        print('Partial evaluation',len(df))


if __name__=='__main__':
    main()
