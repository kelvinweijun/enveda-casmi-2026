"""Independent replay of the locked genus rule on older full predictions."""
import json
from importlib import import_module
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

test=import_module('187_test_isomer_support')
replay=import_module('118_validate_mass_calibration')


def main():
    RDLogger.DisableLog('rdApp.*')
    table=pd.read_parquet(test.study.OUT/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    table=table.loc[~table.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    links=table.groupby('ik14').genus.agg(frozenset).to_dict()
    answers=pd.read_parquet(test.study.DATA/'catalogue_engine_replay/confirmed.parquet')
    report={}
    for name,q,parent,y in replay.panels():
        if name in ['GNPS','MassBank']:
            continue
        rows=[]
        formula={}
        for mid in y.index:
            mols=[Chem.MolFromSmiles(s) for s in parent[mid][:8]]
            keys=[Chem.MolToInchiKey(m)[:14] if m else '' for m in mols]
            formula[mid]=[CalcMolFormula(m) if m else '' for m in mols]
            rank=int(answers.at[name+'/'+mid,'parent_rank'])
            rows.append((mid,keys,rank))
        local={k:links.get(k,()) for _,keys,_ in rows for k in keys}
        result=[]
        for (mid,keys,rank),support in zip(rows,test.study.votes(rows,local)):
            order=test.guarded(keys,formula[mid],[len(local[k]) for k in keys],support,'genus')
            after=order.index(rank-1)+1 if 0<rank<=len(order) else rank
            result.append(dict(mid=mid,base=rank,after=after,changed=order!=list(range(len(keys)))))
        df=pd.DataFrame(result)
        df.to_csv(test.study.OUT/(name+'_genus.csv'),index=False)
        report[name]=dict(test.study.paired(df.base,df.after),changed=int(df.changed.sum()))
        print(name,report[name],flush=True)
    (test.study.OUT/'archive_genus.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
