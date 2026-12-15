"""Replay the twelve models only where a same-formula, better documented leader is possible."""
from importlib import import_module
import json
from pathlib import Path
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

four=import_module('175_neural_shortlist_replay')
fusion=import_module('191_replay_iter17')
DEST=fusion.SOURCE/'first_place/native'
PANELS={'archive':four.DATA/'archive_replay/scored',
        'development':four.ROOT/'anchor_control_results/shadow509',
        'independent':four.ROOT/'anchor_control_results/shadow509_independent'}


def inventory():
    t=pd.read_parquet(fusion.SOURCE/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    t=t.loc[~t.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    links=t.groupby('ik14').genus.agg(frozenset).to_dict()
    records={}
    for name,d in PANELS.items():
        rows=pd.read_csv(d/'shadow_anchor.csv',dtype=str).set_index('molecule_id').smiles
        strength=pd.read_parquet(d/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max'])
        lib=strength.groupby('molecule_id').library_max.max().to_dict()
        for key,text in rows.items():
            mid=name+'__'+key
            seq=text.split(';')[:25]
            mols=[Chem.MolFromSmiles(s) for s in seq]
            forms=[CalcMolFormula(m) if m else '' for m in mols]
            ids=[Chem.MolToInchiKey(m)[:14] if m else '' for m in mols]
            degree=[len(links.get(k,())) for k in ids]
            eligible=(len(seq)>=3 and lib.get(key,1.)<.8 and bool(forms[0]) and
                      any(d>degree[0] and f==forms[0] for d,f in zip(degree,forms)))
            records[mid]=dict(panel=name,key=key,eligible=bool(eligible),smiles=seq,forms=forms,ids=ids,
                              library=float(lib.get(key,1.)),degree=degree)
    return records,links


def main():
    RDLogger.DisableLog('rdApp.*')
    DEST.mkdir(exist_ok=True,parents=True)
    records,_=inventory()
    assert len(records)==472
    wanted={m:r for m,r in records.items() if r['eligible']}
    print('Eligible',len(wanted),flush=True)
    (DEST/'inventory.json').write_text(json.dumps(records))
    q=[]
    for name,d in PANELS.items():
        frame=pd.read_parquet(d/'effective_query_spectra.parquet')
        frame['molecule_id']=name+'__'+frame.molecule_id.astype(str)
        q.append(frame.loc[frame.molecule_id.isin(wanted)])
    q=pd.concat(q,ignore_index=True)
    assert set(q.molecule_id)==set(wanted)
    tasks=[(wanted[m]['panel'],m,g) for m,g in q.groupby('molecule_id') if not (DEST/(m+'.json')).exists()]
    fixed={m:(r['ids'],r['smiles']) for m,r in wanted.items()}
    for i in range(0,len(tasks),16):
        four.compute(tasks[i:i+16],depth=25,fixed=fixed,destination=DEST)
        print('Four-model batch',i//16+1,'complete',flush=True)
    jn={n:{} for n in four.NAMES}
    for m,r in wanted.items():
        item=json.loads((DEST/(m+'.json')).read_bytes())
        assert item['smiles']==r['smiles']
        for n in four.NAMES:
            jn[n][m]=dict(zip(item['smiles'],item['scores'][n]))
    sub=pd.DataFrame([dict(molecule_id=m,smiles=';'.join(r['smiles'])) for m,r in wanted.items()])
    fusion.run(['native_first'],prepared=(sub,q,jn))


if __name__=='__main__':
    main()
