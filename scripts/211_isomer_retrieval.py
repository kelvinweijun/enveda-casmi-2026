"""Search beyond the top 25 for formula-matched neighbours of the first guesses.

The shortlists are saved proxy inputs, before the final neural stage.
All scoring takes place after proposal selection.
"""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
BASE=DATA/'silver_dec13'
OUT=DATA/'silver_dec14'/'neighbours'


def panel():
    rows=json.loads((BASE/'first_place/native/inventory.json').read_bytes())
    y=pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet')
    for m,r in rows.items():
        row=y.loc[r['panel']+'/'+r['key']]
        yield r['panel'],m,r['smiles'],int(row.parent_rank),row.answer,r['library']
    sample=pd.read_csv(BASE/'second_slot/matched_ranks.csv')
    for name in ['prospective_natural_products','tims_reference_validation']:
        src=DATA/name
        answers=pd.read_parquet(src/'truth.parquet')
        c=json.loads(next(src.glob('scorer_lists*')).read_bytes())
        original=json.loads((src/'anchors.json').read_bytes())
        for m in sample.loc[sample.source.eq(name),'mid']:
            seq=original[m]['observed'][:25]
            labels=c[m]['channels']['parent']
            assert len(seq)==len(labels)
            ident=answers.at[m,'identity']
            pos=labels.index(ident)+1 if ident in labels else 0
            yield name,m,seq,pos,answers.at[m,'normalized_smiles'],0.


def retrieve(seq,pool,degree,fp):
    mols=[Chem.MolFromSmiles(s) for s in seq]
    if len(mols)<3 or any(mol is None for mol in mols):
        return []
    formula=CalcMolFormula(mols[0])
    refs=[mol for mol in mols[:6] if CalcMolFormula(mol)==formula]
    if len(refs)<2 or formula not in pool:
        return []
    seen={Chem.MolToInchiKey(mol)[:14] for mol in mols}
    fps=[fp.GetFingerprint(mol) for mol in refs]
    hits=[]
    for k,s in pool[formula]:
        if k in seen:
            continue
        mol=Chem.MolFromSmiles(s)
        if mol is None or CalcMolFormula(mol)!=formula:
            continue
        raw=Chem.MolToInchiKey(mol)[:14]
        if raw in seen:
            continue
        sims=DataStructs.BulkTanimotoSimilarity(fp.GetFingerprint(mol),fps)
        sim=(sims[0]+sum(sims)/len(sims))*.5
        hits.append((s,sim,degree.get(raw,0)))
    return hits


def propose(hits):
    if not hits:
        return {}
    close=max(hits,key=lambda x:x[1])
    documented=max(hits,key=lambda x:x[2])
    both=max(hits,key=lambda x:x[1]+.08*np.log1p(x[2]))
    out={'similarity':close,'blend':both}
    if documented[2]:
        out['taxonomy']=documented
    if close[0]==documented[0] and close[2]:
        out['agreement']=close
    if close[1]>=.5 and close[2]:
        out['local']=close
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    RDLogger.DisableLog('rdApp.*')
    items=list(panel())
    formulas={CalcMolFormula(Chem.MolFromSmiles(seq[0])) for _,_,seq,*_ in items if seq}
    pool=pd.read_parquet(DATA/'outside_pool/pool_meta.parquet',columns=['key','formula','smiles'])
    db={f:list(zip(g.key,g.smiles)) for f,g in pool[pool.formula.isin(formulas)].groupby('formula',observed=True)}
    tax=pd.read_parquet(BASE/'lotus_structure_genus.parquet',columns=['ik14','genus']).dropna()
    degree=tax.loc[~tax.genus.str.lower().isin(['unknown','unclassified','uncultured'])].groupby('ik14').genus.nunique().to_dict()
    fp=GetMorganGenerator(radius=2,fpSize=2048)
    print(len(items),'queries',sum(map(len,db.values())),'pool candidates',flush=True)
    data=[]
    for i,(source,m,seq,pos,answer,lib) in enumerate(items):
        hits=retrieve(seq,db,degree,fp) if lib<.8 else []
        proposed=propose(hits)
        found=connectivity(answer) if proposed and not pos else None
        row=dict(source=source,mid=m,base=pos,available=len(hits),length=len(seq))
        for key,(s,sim,n) in proposed.items():
            row[key]=int(bool(found and connectivity(s)==found))
            row[key+'_sim']=sim
            row[key+'_degree']=n
        data.append(row)
        if (i+1)%100==0:
            print('processed',i+1,flush=True)
    d=pd.DataFrame(data)
    d.to_csv(OUT/'ranks.csv',index=False)
    results=[]
    for source,g in d.groupby('source'):
        for key in ('similarity','taxonomy','blend','agreement','local'):
            if key not in g:
                continue
            changed=g[key].notna()
            won=g[key].eq(1)
            for insert in (5,12,25):
                slot=np.minimum(g.length+1,insert)
                after=g.base+(changed&g.base.ge(slot)).astype(int)
                after=after.where(after<=25,0).where(~won,slot)
                diff=1/after.replace(0,np.inf)-1/g.base.replace(0,np.inf)
                results.append(dict(source=source,method=key,slot=insert,n=len(g),misses=g.base.eq(0).sum(),
                    changed=changed.sum(),recovered=won.sum(),hurt=diff.lt(0).sum(),lost=(g.base.gt(0)&after.eq(0)).sum(),
                    delta=diff.mean()))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary[summary.slot.eq(5)].round(5).to_string(index=False))


if __name__=='__main__':
    main()
