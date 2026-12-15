"""Separate simple LOTUS coverage from genus support within exact-formula groups."""
from importlib import import_module
import json
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

study=import_module('186_test_genus_consensus')


def guarded(keys,formulas,counts,support,method):
    order=list(range(len(keys)))
    for f in set(formulas[1:8]):
        slots=[i for i in range(1,min(8,len(keys))) if formulas[i]==f]
        if not f or len(slots)<2:
            continue
        first=slots[0]
        if counts[first]:
            continue
        for i in slots[1:]:
            if counts[i] and (method=='presence' or support[i]>=2):
                order[first],order[i]=i,first
                break
    return order


def main():
    RDLogger.DisableLog('rdApp.*')
    t=pd.read_parquet(study.OUT/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    t=t.loc[~t.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    genera=t.groupby('ik14').genus.agg(frozenset).to_dict()
    candidates=pd.read_parquet('tools/_panel/main_candidates.parquet')
    output={}
    for name,rows in study.panels():
        links={k:genera.get(k,()) for _,keys,_ in rows for k in keys}
        votes=study.votes(rows,links)
        base=pd.Series([y for _,_,y in rows])
        summary={}
        if name not in study.fit.FOLDERS:
            x=candidates.loc[candidates.scenario.eq(name) & candidates['rank'].le(8)].sort_values('rank')
            formulas=x.groupby('molecule',observed=True).formula.agg(list).to_dict()
        else:
            formulas={}
            for mid,keys,_ in rows:
                r=json.loads((study.fit.project.OUT/(mid+'.json')).read_bytes())
                lookup={Chem.MolToInchiKey(m)[:14]:CalcMolFormula(m)
                        for s in r['smiles'] if (m:=Chem.MolFromSmiles(s)) is not None}
                formulas[mid]=[lookup[k] for k in keys]
        for method in ('presence','genus'):
            after=[]
            edits=0
            for (mid,keys,y),v in zip(rows,votes):
                f=formulas[mid]
                assert len(f)==len(keys)
                order=guarded(keys,f,[len(links[k]) for k in keys],v,method)
                assert sorted(order)==list(range(len(keys))) and (not keys or order[0]==0)
                assert [f[i] for i in order]==f
                edits+=int(order!=list(range(len(keys))))
                after.append(order.index(y-1)+1 if y else 0)
            z=study.paired(base,pd.Series(after))
            z['edits']=edits
            print(name,method,edits,z['wins'],z['losses'],round(z['delta'],5),flush=True)
            summary[method]=z
        output[name]=summary
    (study.OUT/'isomer_replay.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
