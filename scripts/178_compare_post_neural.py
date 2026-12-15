"""Estimate incremental gain after same-formula neural swaps and simulated tail fusion."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

fit=import_module('177_fit_neural_likelihood')
from casmi.differential_neural import move_guess,neural_proposals
from casmi.neural_likelihood import choice_order,shortlist_features


def incumbent(x,formulas,policy):
    n=len(x)
    order=list(range(n))
    if n<2 or not np.isfinite(x).all():
        return order
    normalized=(x-x.mean(0))/np.maximum(x.std(0),1.e-8)
    if policy=='tail':
        return order
    if policy=='fused':
        # Stress test with a strong first guess across formulas, using the
        # public four-model weighting for lists without forward simulations.
        score=normalized@np.array([.48,.22,.16,.14])-np.log1p(order)
        return list(np.argsort(-score,kind='stable'))
    margin=(normalized-normalized[0]).min(1)
    ok=[i for i in order[1:] if formulas[i]==formulas[0] and margin[i]>0.]
    return move_guess(order,max(ok,key=lambda j:margin[j])) if ok else order


def evaluate(record,answer,weights,policy):
    keys=record['keys']
    x=np.array([record['scores'][k] for k in fit.project.NAMES],float).T
    formulas=[CalcMolFormula(Chem.MolFromSmiles(s)) for s in record['smiles']]
    base=incumbent(x,formulas,policy)
    keys=[keys[i] for i in base]
    x=x[base]
    formulas=[formulas[i] for i in base]
    def rank(order):
        return order.index(answer)+1 if answer in order else 0
    row=dict(parent=rank(keys),source=record['source'],policy=policy)
    features=shortlist_features(x,formulas) if len(x) else None
    moves=neural_proposals(keys,x,formulas)
    learned=choice_order(features,weights,1.)[0] if features is not None else 0
    for tag,j in [('choice',learned),('strong',moves['strong']),('formula',moves['formula']),
                  ('confirmed',learned if learned==moves['absolute'] else 0),
                  ('choice_formula',learned if learned and formulas[learned]!=formulas[0] else 0),
                  ('choice_isomer',learned if learned and formulas[learned]==formulas[0] else 0)]:
        row[tag]=rank(move_guess(keys,j))
        row[tag+'_edit']=int(j>0)
    return row


def main():
    RDLogger.DisableLog('rdApp.*')
    train_mb=pd.read_parquet(fit.project.DATA/'massbank_external_panel/truth.parquet')
    weights=json.loads((fit.OUT/'model.json').read_bytes())['weights']
    oof={'GNPS':fit.fit([r for r in fit.load('MassBank') if train_mb.license[r[0]]=='CC BY'])[0],
         'MassBank':fit.fit(list(fit.load('GNPS')))[0]}
    rows=[]
    for label,folder in fit.FOLDERS.items():
        truth=pd.read_parquet(fit.project.DATA/folder/'truth.parquet')
        for mid,answer in truth.identity.items():
            path=fit.project.OUT/(mid+'.json')
            if not path.exists():
                continue
            r=json.loads(path.read_bytes())
            for policy in ('tail','unanimous','fused'):
                rows.append(dict(molecule=mid,**evaluate(r,answer,oof.get(label,weights),policy)))
    df=pd.DataFrame(rows)
    df.loc[df.source.isin(oof),'source']='source_held_out'
    result={}
    for (source,policy),g in df.groupby(['source','policy']):
        stats={}
        for k in [s[:-5] for s in g if s.endswith('_edit')]:
            stats[k]=dict(**fit.bench.paired(g.parent,g[k]),edits=int(g[k+'_edit'].sum()))
        result[source+'/'+policy]=stats
        print(source,policy,len(g),[(k,round(v['delta'],4),v['wins'],v['losses'],v['edits']) for k,v in stats.items()])
    if len(df)==374*3:
        df.to_parquet(fit.OUT/'post_neural.parquet',index=False)
        (fit.OUT/'post_neural.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
