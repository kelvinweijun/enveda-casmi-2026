"""Replay formula choice on complete lists and test the value of scoring the remaining guesses."""
from importlib import import_module
import json

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

post=import_module('178_compare_post_neural')
fit=post.fit
from casmi.neural_likelihood import choice_order,shortlist_features

OUT=fit.project.ASSETS/'full'


def first_stage(formulas,x,w):
    n=min(12,len(x))
    features=shortlist_features(x[:n],formulas[:n]) if n>=2 else None
    if features is None:
        return 0
    i=choice_order(features,w,1.)[0]
    return i if formulas[i]!=formulas[0] else 0


def evaluate(mid,answer,weights,policy):
    record=json.loads((OUT/(mid+'.json')).read_bytes())
    short=json.loads((fit.project.OUT/(mid+'.json')).read_bytes())
    if record['keys'][:12]!=short['keys']:
        raise ValueError('Candidate inventory drift')
    keys=record['keys']
    x=np.asarray([record['scores'][k] for k in fit.project.NAMES],float).T
    formulas=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in record['smiles']]
    order=post.incumbent(x,formulas,policy)
    keys=[keys[i] for i in order]
    formulas=[formulas[i] for i in order]
    x=x[order]
    n=len(keys)
    def rank(order):
        return order.index(keys.index(answer))+1 if answer in keys else 0
    parent=list(range(n))
    current=post.move_guess(parent,first_stage(formulas,x,weights))
    row=dict(mid=mid,policy=policy,source=record['source'],original=rank(parent),control=rank(current))
    proposals={}
    features=shortlist_features(x,formulas) if n>=2 else None
    if features is not None:
        f,valid=features
        evidence=f@weights
        evidence[~valid]=-np.inf
        order=choice_order(features,weights,1.,True)
        best=order[0]
        proposals['full']=order
        proposals['formula']=post.move_guess(parent,best) if formulas[0]!=formulas[best] else parent
        proposals['tail']=[current[0]]+[i for i in order if i!=current[0]]
        proposals['third']=current[:2]+[i for i in order if i not in current[:2]]
        # Admit one challenger only if it beats all earlier options from an
        # independent formula or if it is separated from its closest rival.
        remaining=[i for i in order if i!=current[0] and valid[i]]
        challenge=remaining[0] if remaining else 0
        advantage=evidence[challenge]-evidence[current[0]]
        gap=evidence[challenge]-evidence[remaining[1]] if len(remaining)>1 else 0.
        for tag,keep in [('deep',challenge>=12 and advantage>0.),
                         ('backup',challenge>=2 and gap>.5 and advantage>-1.),
                         ('isolated',challenge>=2 and gap>1. and advantage>1.)]:
            proposals[tag]=post.move_guess(current,current.index(challenge),1 if tag=='isolated' else 2) if keep else current
    for k in ('full','formula','tail','third','deep','backup','isolated'):
        guess=proposals.get(k,current)
        assert sorted(guess)==parent
        row[k]=rank(guess)
        row[k+'_changed']=guess!=current
    return row


def main():
    RDLogger.DisableLog('rdApp.*')
    labels=['GNPS','MassBank','confirmation']
    train_mb=pd.read_parquet(fit.project.DATA/'massbank_external_panel/truth.parquet')
    weights={'GNPS':fit.fit([r for r in fit.load('MassBank') if train_mb.license[r[0]]=='CC BY'])[0],
             'MassBank':fit.fit(list(fit.load('GNPS')))[0],
             'confirmation':json.loads((fit.OUT/'model.json').read_bytes())['weights']}
    rows=[]
    for label in labels:
        truth=pd.read_parquet(fit.project.DATA/fit.FOLDERS[label]/'truth.parquet')
        for mid,answer in truth.identity.items():
            if not (OUT/(mid+'.json')).exists():
                continue
            for policy in ('tail','unanimous','fused'):
                rows.append(evaluate(mid,answer,weights[label],policy))
    df=pd.DataFrame(rows)
    df.loc[df.source!='confirmation','source']='development'
    stats={}
    for (source,policy),g in df.groupby(['source','policy']):
        metrics={k:dict(**fit.bench.paired(g.control,g[k]),changes=int(g[k+'_changed'].sum()))
                 for k in ('full','formula','tail','third','deep','backup','isolated')}
        stats[source+'/'+policy]=dict(metrics=metrics,n=len(g),misses=int(g.original.eq(0).sum()),
            beyond12=int(g.original.gt(12).sum()),original=fit.bench.paired(g.original,g.control))
        print(source,policy,len(g),[(k,round(v['delta'],4),v['wins'],v['losses']) for k,v in metrics.items()])
    if len(rows)==474:
        df.to_parquet(OUT/'decisions.parquet',index=False)
        (OUT/'report.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    else:
        print('Incomplete',len(rows)//3,'of 158')


if __name__=='__main__':
    main()
