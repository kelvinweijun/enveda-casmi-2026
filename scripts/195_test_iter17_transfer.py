"""Test the locked scale, independent votes, mass band and taxonomy on distinct panels."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt,CalcMolFormula

val=import_module('192_validate_iter17_agreement')
mass=import_module('185_test_mass_top8')
bio=import_module('187_test_isomer_support')
scale=import_module('194_build_iter17_scaled')
from casmi.consensus_tail import dual_order

OUT=val.replay.SOURCE/'transfer'


def inventory():
    panels={}
    for run,sub in [('GNPS_MassBank_confirmation','full'),
                    ('prospective_natural_products_tims_reference_validation','predictions')]:
        raw=json.loads((val.OUT/run/'outputs.json').read_bytes())
        for mid,row in raw.items():
            r=json.loads((val.replay.DATA/'neural_replay'/sub/(mid+'.json')).read_bytes())
            assert r['smiles']==row['smiles']
            panels.setdefault(r['source'],{})[mid]=(row,r['keys'])
    return panels


def permutations(row,policy):
    mols=[Chem.MolFromSmiles(s) for s in row['smiles']]
    formulas=[CalcMolFormula(m) for m in mols]
    masses=np.array([CalcExactMolWt(m) for m in mols])
    x=np.array(row['scores'])
    full=row['names']==val.EXPECTED and x.shape[1]==12 and len(row['jn4'])==len(x)
    idx=val.post.incumbent(x[:,8:],formulas,policy) if full else list(range(len(mols)))
    signal=np.array(row['signal'])[idx]
    dual=dual_order(signal,np.array(row['jn4'])[idx] if full else [],np.array(row['self_score'])[idx])
    orders={'base':scale.rank(signal,.31),'scaled':scale.rank(signal,.87),'dual':dual}
    return {k:[idx[i] for i in order] for k,order in orders.items()},formulas,masses,[Chem.MolToInchiKey(m)[:14] for m in mols]


def evaluate(name,panel,policy,links):
    d=val.replay.DATA/val.replay.FOLDERS[name]
    measured=mass.observed(pd.read_parquet(d/'queries.parquet'))
    truth=pd.read_parquet(d/'truth.parquet')
    packed={m:permutations(row,policy) for m,(row,_) in panel.items()}
    rows=[]
    for mid,(orders,form,masses,ik) in packed.items():
        for tag in ('base','scaled','dual'):
            order=orders[tag]
            by_mass=mass.order(masses[order],measured.get(mid,[]),np.nan,'tail')
            orders[tag+'_mass']=[order[j] for j in by_mass]
    for tag in ('base','scaled','dual','base_mass','scaled_mass','dual_mass'):
        cohort=[(m,[ik[i] for i in orders[tag][:8]],0) for m,(orders,_,_,ik) in packed.items()]
        local={k:links.get(k,()) for _,keys,_ in cohort for k in keys}
        for (mid,keys,_),votes in zip(cohort,bio.study.votes(cohort,local)):
            orders,form,_,_=packed[mid]
            order=orders[tag]
            top=bio.guarded(keys,[form[i] for i in order[:8]],[len(local[k]) for k in keys],votes,'genus')
            orders[tag+'_genus']=[order[j] for j in top]+order[8:]
    for mid,(orders,_,_,_) in packed.items():
        keys=panel[mid][1]
        y=truth.at[mid,'identity']
        record=dict(mid=mid,source=name,policy=policy,identity=y,
                    stage='extra' if name=='MassBank' and truth.at[mid,'license']!='CC BY' else name)
        for tag,order in orders.items():
            assert order[0]==orders['base'][0] and sorted(order)==list(range(len(keys)))
            record[tag]=order.index(keys.index(y))+1 if y in keys else 0
            record[tag+'_edits']=order!=orders['base']
        rows.append(record)
    return rows


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    t=pd.read_parquet(val.replay.SOURCE/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    t=t.loc[~t.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    links=t.groupby('ik14').genus.agg(frozenset).to_dict()
    rows=[]
    for name,panel in inventory().items():
        for policy in ('fused','c2'):
            rows.extend(evaluate(name,panel,policy,links))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'ranks.csv',index=False)
    previous=pd.read_csv(val.replay.SOURCE/'scaled/ranks.csv')
    compare=previous.merge(df,on=['mid','policy'],suffixes=('_prev',''),validate='one_to_one')
    assert len(compare)==316 and compare.parent.equals(compare.base) and compare.scaled_prev.equals(compare.scaled)
    report={}
    for (stage,policy),g in df.groupby(['stage','policy']):
        r={}
        for tag in (s[:-6] for s in df if s.endswith('_edits') and s!='base_edits'):
            r[tag]=dict(val.paired(g.base,g[tag]),edits=int(g[tag+'_edits'].sum()))
        report[stage+'/'+policy]=r
        print(stage,policy,len(g),round(r['scaled']['base_mrr'],4),
              *[f"{tag} {r[tag]['delta']:+.5f} ({r[tag]['wins']}/{r[tag]['losses']})"
                for tag in ['scaled','dual','base_mass_genus','scaled_mass_genus','dual_mass_genus']],flush=True)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
