"""Measure false promotions on a deliberately strong, catalog-only timsTOF starting order.

Retain the public panel's existing order among reconstructible pool structures.
No truth is used to choose rows or run a model. Sources can overlap with training.
"""
from importlib import import_module
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

history=import_module('198_replay_native_first')
sources=import_module('157_validate_competitive_fragments')
fusion=history.fusion
study=import_module('202_compare_first_parents')
from casmi.scoring_identity import connectivity

OUT=study.DATA/'false_promotion'


def freeze():
    table=pd.read_parquet(sources.PANEL/'main_candidates.parquet')
    keep=table.scenario.eq('structure_in_pool_no_reference') & table.pool_row.ge(0)
    table=table.loc[keep].sort_values('rank',kind='stable')
    pool=pd.read_parquet(fusion.DATA/'outside_pool/pool_meta.parquet',columns=['key','smiles'])
    tax=pd.read_parquet(study.DATA/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    tax=tax.loc[~tax.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    links=tax.groupby('ik14').genus.agg(frozenset).to_dict()
    records={}
    for mid,g in table.groupby('molecule',observed=True):
        g=g.head(25)
        candidates=pool.iloc[g.pool_row.to_numpy()]
        assert candidates.key.tolist()==g.candidate_key.tolist()
        mols=[Chem.MolFromSmiles(s) for s in candidates.smiles]
        ids=[Chem.MolToInchiKey(m)[:14] for m in mols]
        forms=[CalcMolFormula(m) for m in mols]
        degree=[len(links.get(k,())) for k in ids]
        eligible=len(ids)>=3 and g.lib_max.max()<.8 and any(
            f==forms[0] and n>degree[0] for f,n in zip(forms,degree))
        records[mid]=dict(smiles=candidates.smiles.tolist(),keys=candidates.key.tolist(),ids=ids,
                          forms=forms,library=float(g.lib_max.max()),eligible=bool(eligible))
    assert len(records)==250
    return records,links


def inference(records):
    wanted={k:r for k,r in records.items() if r['eligible']}
    print('Eligible',len(wanted),'of',len(records),flush=True)
    ids=pd.read_parquet(sources.PANEL/'casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key'])
    _,q,_=next(sources.sources(dict(zip(ids.inchikey14,ids.scorer_key))))
    q=q.loc[q.molecule_id.isin(wanted)].copy()
    assert set(q.molecule_id)==set(wanted)
    jobs=[('native_stress',m,g) for m,g in q.groupby('molecule_id') if not (OUT/(m+'.json')).exists()]
    fixed={m:(r['keys'],r['smiles']) for m,r in wanted.items()}
    for i in range(0,len(jobs),12):
        history.four.compute(jobs[i:i+12],depth=25,fixed=fixed,destination=OUT)
        print('Completed',min(i+12,len(jobs)),'of',len(jobs),flush=True)
    jn={n:{} for n in history.four.NAMES}
    for mid,r in wanted.items():
        result=json.loads((OUT/(mid+'.json')).read_bytes())
        assert result['smiles']==r['smiles']
        for n in jn:
            jn[n][mid]=dict(zip(r['smiles'],result['scores'][n]))
    sub=pd.DataFrame([dict(molecule_id=m,smiles=';'.join(r['smiles'])) for m,r in wanted.items()])
    path=fusion.OUT/'native_stress/outputs.json'
    if not path.exists():
        fusion.run(['native_stress'],prepared=(sub,q,jn))
    outputs=json.loads(path.read_bytes())
    assert set(outputs)==set(wanted) and all(outputs[m]['smiles']==r['smiles'] for m,r in wanted.items())
    return outputs


def grade(records,links,scored):
    previous=pd.read_parquet(fusion.DATA/'catalogue_engine_replay/confirmed.parquet')
    historical={connectivity(s) for s in previous.answer}
    cases={mid:(r['forms'],r['ids'],r['keys'].index(mid) if mid in r['keys'] else -1,scored.get(mid),
                list(range(len(r['keys']))),'stress') for mid,r in records.items()}
    table=[]
    report={}
    for scale in [.31,.87]:
        result=study.score(cases,links,scale)
        for mid,x in result.items():
            swap=x['pair']>=0
            after=3-x['before'] if swap and x['before'] in (1,2) else x['before']
            table.append(dict(mid=mid,scale=scale,eligible=records[mid]['eligible'],swap=swap,
                              overlap=mid in historical,before=x['before'],after=after))
    frame=pd.DataFrame(table)
    frame.to_csv(OUT/'ranks.csv',index=False)
    for (scale,overlap),g in frame.groupby(['scale','overlap']):
        metrics=dict(study.study.val.paired(g.before,g.after),edits=int(g.swap.sum()),eligible=int(g.eligible.sum()))
        report[str(scale)+'/'+str(overlap)]=metrics
        print(scale,overlap,metrics,flush=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    records,links=freeze()
    (OUT/'inventory.json').write_text(json.dumps(records))
    grade(records,links,inference(records))
