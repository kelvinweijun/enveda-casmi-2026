"""Check the fixed vendor-plus-literature rule on other queries and upstream orders."""
from importlib import import_module
import json
import pandas as pd
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize

base=import_module('220_validate_supply')
from casmi.scoring_identity import scored_rank

OUT=base.OUT
DATA=OUT.parent.parent
PARENT=base.parent


def holdout():
    y=pd.read_parquet(DATA/'targetmol_holdout/truth.parquet')
    previous=pd.read_csv(DATA/'silver_dec13/second_slot/matched_ranks.csv')
    prior=pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet')
    old={Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in prior.answer}
    old.update(previous.identity)
    old.update(pd.read_csv(DATA/'silver_dec13/false_promotion/ranks.csv').mid)
    ranks=pd.read_parquet(DATA/'targetmol_database/ranks.parquet')
    rows=[]
    for mid,row in y.iterrows():
        if row.identity in old or Chem.MolToInchiKey(Chem.MolFromSmiles(row.normalized_smiles))[:14] in old:
            continue
        seq=json.loads((DATA/'targetmol_database'/(mid+'.json')).read_bytes())['ranks']['parent']
        mols=[Chem.MolFromSmiles(s) for s in seq[:8]]
        rows.append(dict(mid=mid,seq=seq,keys=[Chem.MolToInchiKey(m)[:14] for m in mols],
                         forms=[CalcMolFormula(m) for m in mols],truth=row.normalized_smiles,
                         before=int(ranks.at[mid,'parent'])))
    return rows


def main():
    RDLogger.DisableLog('rdApp.*')
    rows=holdout()
    print('Additional TargetMol',len(rows),flush=True)
    lookup=base.load_evidence(OUT,DATA/'outside_pool/pool_meta.parquet',{k for r in rows for k in r['keys']})
    checks=[]
    for r in rows:
        pos=base.choice(r['forms'],[lookup.get(k) for k in r['keys']],'independent')
        order=r['seq'].copy()
        after=r['before']
        if pos!=1:
            order[1],order[pos]=order[pos],order[1]
            after=scored_rank(order,r['truth'])
        checks.append(dict(mid=r['mid'],before=r['before'],after=after,edited=pos!=1))
    df=pd.DataFrame(checks)
    df.to_csv(OUT/'additional.csv',index=False)
    print(int(df.edited.sum()),PARENT.study.val.paired(df.before,df.after),flush=True)
    examples=[]
    for label,cases,links in PARENT.panels():
        if label!='mixed':
            continue
        lookup=base.load_evidence(OUT,DATA/'outside_pool/pool_meta.parquet',{k for f,ids,*_ in cases.values() for k in ids})
        for policy in ('fused','c2','tail'):
            profiles={m:(f,ids,y,r,PARENT.study.val.post.incumbent(np.array(r['scores'])[:,8:],f,policy),name)
                      for m,(f,ids,y,r,idx,name) in cases.items()}
            for mid,row in PARENT.score(profiles,links,.31).items():
                f,ids,y,r,idx,name=profiles[mid]
                order=row['order']
                pos=base.choice([f[j] for j in order],[lookup.get(ids[j]) for j in order],'independent')
                order[1],order[pos]=order[pos],order[1]
                examples.append(dict(mid=mid,source=name,parent=policy,before=row['before'],
                                     after=order.index(y)+1 if y>=0 else 0,edit=pos!=1))
    df=pd.DataFrame(examples)
    df.to_csv(OUT/'alternative_parents.csv',index=False)
    for policy,g in df.groupby('parent'):
        print(policy,int(g.edit.sum()),PARENT.study.val.paired(g.before,g.after),flush=True)


if __name__=='__main__':
    main()
