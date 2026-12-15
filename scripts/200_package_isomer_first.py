"""Prepare a private local notebook with no automatic upload or submission."""
from importlib import import_module
from pathlib import Path
import hashlib
import inspect
import json
import tempfile
import pandas as pd
from rdkit import RDLogger

builder=import_module('196_build_scaled_isomers')
study=builder.study
DATA=builder.DATA


def first_isomer(work,lotus,signals):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from math import isfinite
    occurrences=pd.read_parquet(lotus,columns=['ik14','genus']).dropna(subset=['genus'])
    occurrences=occurrences.loc[~occurrences.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    counts=occurrences.groupby('ik14').genus.nunique().to_dict()
    df=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    edits=[]
    seen=0
    for i,mid in enumerate(df.molecule_id):
        seq=df.smiles.iat[i].split(';')
        if len(seq)<2 or mid not in signals:
            continue
        a,b=seq[:2]
        values=signals[mid]
        if not all(isfinite(values.get(s,float('nan'))) for s in (a,b)):
            continue
        seen+=1
        if values[b]<=values[a]:
            continue
        x,y=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b)
        if not x or not y or CalcMolFormula(x)!=CalcMolFormula(y):
            continue
        left,right=Chem.MolToInchiKey(x)[:14],Chem.MolToInchiKey(y)[:14]
        if not left or not right or counts.get(right,0)<=counts.get(left,0):
            continue
        df.at[i,'smiles']=';'.join([b,a,*seq[2:]])
        edits.append(mid)
    if edits:
        tmp=work/'first_pair.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    return dict(molecules=len(df),checked=seen,changes=len(edits))


def replay(src):
    views=study.inventory()
    expected=pd.read_csv(DATA/'first_place/votes.csv').set_index('mid')
    expected=expected.loc[expected.isomer.eq(1)&expected.degree.gt(0)&expected.signal.gt(0)]
    signals={}
    rows=[]
    for name,items in views.items():
        for mid,(r,keys) in items.items():
            orders,*_=study.permutations(r,'fused')
            order=orders['scaled']
            rows.append((mid,';'.join(r['smiles'][i] for i in order)))
            signals[mid]=dict(zip(r['smiles'],r['signal']))
    ns={}
    exec(compile(src,'first_isomer','exec'),ns)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        path=work/'submission.csv'
        lotus=DATA/'lotus_structure_genus.parquet'
        pd.DataFrame(rows,columns=['molecule_id','smiles']).to_csv(path,index=False)
        ns['apply_genus'](work,lotus)
        before=pd.read_csv(path,dtype=str)
        test=ns['first_isomer'](work,lotus,{})
        assert test['changes']==0
        info=ns['first_isomer'](work,lotus,signals)
        after=pd.read_csv(path,dtype=str)
        assert before.molecule_id.equals(after.molecule_id)
        changed=before.smiles.ne(after.smiles)
        assert set(before.loc[changed,'molecule_id'])==set(expected.index)
        for a,b in zip(before.smiles[changed],after.smiles[changed]):
            seq=a.split(';')
            assert b.split(';')==[seq[1],seq[0],*seq[2:]]
    return info


def main():
    RDLogger.DisableLog('rdApp.*')
    nb,meta=builder.verified('kaggle_iter17_scaled_isomers','scaled_isomers')
    src=''.join(nb['cells'][-3]['source'])
    hook='        reordered = [top25[i] for i in order]'
    assert src.count(hook)==1
    insert='''        if (work_dir==Path('/kaggle/working') and len(model_names)==8 and len(jn_cols)==4
                and float(lib_max_map.get(mid,1.))<.80):
            _pair_signal[mid]=dict(zip(top25,map(float,sig)))
'''
    src='_pair_signal={}\n'+src.replace(hook,insert+hook)
    compile(src,'ranker','exec')
    nb['cells'][-3]['source']=src.splitlines(True)
    src=''.join(nb['cells'][-2]['source'])
    hook='try:\n    _isowork='
    assert src.count(hook)==1
    src=src.replace(hook,inspect.getsource(first_isomer)+'\n'+hook)
    check=replay(src.split(hook)[0])
    hook2="    if not globals().get('IS_RERUN'):\n        _isoresult['fusion']"
    assert src.count(hook2)==1
    src=src.replace(hook2,"    _isoresult['pair']=first_isomer(_isowork,next(Path('/kaggle/input').rglob('lotus_structure_genus.parquet')),_pair_signal)\n"+hook2)
    compile(src,'isomer','exec')
    nb['cells'][-2]['source']=src.splitlines(True)
    nb['cells'][-4]['source'].append('\n\nExperimental final stage. Under weak library support, the first two candidates may swap if they have the same formula and the second has both a stronger twelve-model signal and more LOTUS genera.')
    meta.update(id='varianceofx/casmi26-iter17-first-isomer',title='CASMI26 Iter17 First Isomer')
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw)<1048576
    dest=builder.ROOT/'kaggle_iter17_first_isomer'
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_bytes(raw)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    report=dict(entry_sha256=hashlib.sha256(raw).hexdigest(),replay=check,bytes=len(raw))
    (DATA/'first_place/packaged_replay.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
