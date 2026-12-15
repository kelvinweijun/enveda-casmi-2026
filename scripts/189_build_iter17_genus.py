"""Append the formula-preserving LOTUS consensus test to the verified Iter17 control."""
from importlib import import_module
import hashlib
import inspect
import json
import tempfile
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

control=import_module('184_build_iter17_control')
test=import_module('187_test_isomer_support')


def apply_genus(work,lotus):
    from collections import Counter
    import json
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    table=pd.read_parquet(lotus,columns=['ik14','genus']).dropna(subset=['genus'])
    table=table.loc[~table.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    df=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    rows=[]
    forms={}
    for i,s in enumerate(df.smiles):
        mols=[Chem.MolFromSmiles(x) for x in s.split(';')[:8]]
        keys=[Chem.MolToInchiKey(m)[:14] if m else '' for m in mols]
        forms[i]=[CalcMolFormula(m) if m else '' for m in mols]
        rows.append((i,keys,0))
    needed={k for _,keys,_ in rows for k in keys}
    known=table.loc[table.ik14.isin(needed)].groupby('ik14').genus.agg(frozenset).to_dict()
    links={k:known.get(k,()) for k in needed}
    edits=0
    for (i,keys,_),counts in zip(rows,votes(rows,links)):
        order=guarded(keys,forms[i],[len(links[k]) for k in keys],counts,'genus')
        if order==list(range(len(keys))):
            continue
        before=df.at[i,'smiles'].split(';')
        after=[before[j] for j in order]+before[len(order):]
        if (after[0]!=before[0] or sorted(after)!=sorted(before) or before[8:]!=after[8:]
                or [forms[i][j] for j in order]!=forms[i]):
            raise ValueError('Invalid isomer permutation')
        edits+=1
        df.at[i,'smiles']=';'.join(after)
    audit=dict(molecules=len(rows),matched=len(known),changed=edits,first_changes=0,
               formula_changes=0,anchors=len({k[0] for _,k,_ in rows if k and links[k[0]]}))
    if edits:
        tmp=work/'isomer_consensus.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    return audit


def build():
    raw=(control.OUT/'notebook.ipynb').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((control.DATA/'control/packaged_replay.json').read_bytes())['entry_sha256']
    nb=json.loads(raw)
    meta=json.loads((control.OUT/'kernel-metadata.json').read_bytes())
    meta.update(id='varianceofx/casmi26-iter17-isomer-consensus',title='CASMI26 Iter17 Isomer Consensus')
    assert meta['is_private'] and not meta['enable_internet']
    assert 'dmitriigluzdov/casmi26-natural-product-knowledge-table' in meta['dataset_sources']
    funcs='\n'.join(inspect.getsource(f) for f in [test.study.votes,test.guarded,apply_genus])
    cell='''# Independent same-formula implementation inspired by Kaggle discussion 765296
import json,traceback
from pathlib import Path
from collections import Counter
'''+funcs+'''
try:
    _isowork=Path('/kaggle/working')
    _isoresult=apply_genus(_isowork,next(Path('/kaggle/input').rglob('lotus_structure_genus.parquet')))
    if not globals().get('IS_RERUN'):
        _isoresult['fusion']=json.loads((_isowork/'iter17_preview.json').read_bytes())
        (_isowork/'isomer_preview.json').write_text(json.dumps(_isoresult))
    print('Within-formula consensus',_isoresult)
except Exception:
    if not globals().get('IS_RERUN'):
        raise
    traceback.print_exc()
'''
    compile(cell,'isomer_consensus','exec')
    ns={}
    exec('from collections import Counter\n'+funcs,ns)
    replay=import_module('118_validate_mass_calibration')
    checks={}
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)
        for name,_,parent,y in replay.panels():
            if name not in ('archive','development','independent'):
                continue
            df=pd.DataFrame(dict(molecule_id=y.index,smiles=[';'.join(parent[m]) for m in y.index]))
            df.to_csv(work/'submission.csv',index=False)
            info=ns['apply_genus'](work,control.DATA/'lotus_structure_genus.parquet')
            actual=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
            expected=pd.read_csv(control.DATA/(name+'_genus.csv')).set_index('mid')
            assert df.molecule_id.equals(actual.molecule_id)
            for i,mid in enumerate(df.molecule_id):
                a,b=df.smiles[i].split(';'),actual.smiles[i].split(';')
                assert sorted(a)==sorted(b) and a[0]==b[0] and a[8:]==b[8:]
                assert bool(a!=b)==bool(expected.at[mid,'changed'])
                if a!=b:
                    assert replay.scored_rank(b,y[mid])==expected.at[mid,'after']
            checks[name]=info
    nb['cells'].insert(-1,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=cell.splitlines(True)))
    data=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(data)<1048576
    dest=control.ROOT/'kaggle_iter17_isomer'
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_bytes(data)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    out=control.DATA/'isomer'
    out.mkdir(exist_ok=True)
    report=dict(entry_sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),checks=checks)
    (out/'packaged_replay.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    build()
