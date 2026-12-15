"""Create a rank-two-only test against the measured 0.533 Isomer Consensus."""
from importlib import import_module
import hashlib
import inspect
import json
import tempfile
from pathlib import Path
import pandas as pd
from rdkit import RDLogger

bench=import_module('217_protected_runners')
builder=import_module('196_build_scaled_isomers')
ROOT=builder.ROOT
DATA=builder.DATA
DEST=ROOT/'kaggle_protected_runner_533'
OUT=bench.OUT


def runner(order,forms,degree,signal):
    import math
    if len(order)<3 or not forms[0] or forms[1]!=forms[0]:
        return order
    b=signal.get(order[1])
    if b is None or not math.isfinite(b):
        return order
    for j in range(2,min(len(order),8)):
        x=signal.get(order[j])
        if (forms[j]==forms[0] and degree[j]>max(degree[:2]) and x is not None
                and math.isfinite(x) and x>b):
            result=order.copy()
            result[1],result[j]=result[j],result[1]
            return result
    return order


def apply_runner(work,lotus,signals):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    links=pd.read_parquet(lotus,columns=['ik14','genus']).dropna()
    links=links[~links.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    degree=links.groupby('ik14').genus.nunique().to_dict()
    path=work/'submission.csv'
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    edits=checked=0
    for i,mid in enumerate(df.molecule_id):
        if mid not in signals:
            continue
        seq=df.at[i,'smiles'].split(';')
        mols=[Chem.MolFromSmiles(s) for s in seq[:8]]
        if len(mols)<3 or any(m is None for m in mols):
            continue
        checked+=1
        forms=[CalcMolFormula(m) for m in mols]
        counts=[degree.get(Chem.MolToInchiKey(m)[:14],0) for m in mols]
        result=runner(seq,forms,counts,signals[mid])
        if result==seq:
            continue
        if (result[0]!=seq[0] or sorted(result)!=sorted(seq) or result[8:]!=seq[8:]
                or [CalcMolFormula(Chem.MolFromSmiles(s)) for s in result[:8]]!=forms):
            raise ValueError('Unexpected runner-up permutation')
        df.at[i,'smiles']=';'.join(result)
        edits+=1
    if edits:
        tmp=work/'runner.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(path)
    return dict(molecules=len(df),checked=checked,changes=edits,first_changes=0,formula_changes=0)


def replay(src):
    ns={}
    exec(compile(src.split('try:\n    _isowork=')[0],'packaged_runner','exec'),ns)
    expected=pd.read_csv(OUT/'ranks.csv').query("scenario=='base'")
    audit={}
    older=json.loads((DATA/'first_place/native/inventory.json').read_bytes())
    stress=json.loads((DATA/'false_promotion/inventory.json').read_bytes())
    for panel,cases,links in bench.risk.cases():
        old=bench.parent.score(cases,links,.31)
        seqs={}
        signals={}
        for mid,(_,_,_,r,_,_) in cases.items():
            if r:
                seqs[mid]=[r['smiles'][j] for j in old[mid]['order']]
                if r['jn4']:
                    signals[mid]=dict(zip(r['smiles'],r['signal']))
            else:
                info=(stress if panel=='stress' else older)[mid]
                seqs[mid]=[info['smiles'][j] for j in old[mid]['order']]
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            path=work/'submission.csv'
            pd.DataFrame([(m,';'.join(s)) for m,s in seqs.items()],columns=['molecule_id','smiles']).to_csv(path,index=False)
            check=ns['apply_runner'](work,DATA/'lotus_structure_genus.parquet',signals)
            after=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('molecule_id')
            assert list(after.index)==list(seqs)
            table=expected[expected.panel==panel].set_index('mid')
            for mid,seq in seqs.items():
                result=after.at[mid,'smiles'].split(';')
                assert (result!=seq)==bool(table.at[mid,'protected_edit'])
                before=int(table.at[mid,'base'])
                if before:
                    assert result[int(table.at[mid,'protected'])-1]==seq[before-1]
            print(panel,check,flush=True)
            audit[panel]=check
    assert audit['mixed']['changes']>0
    return audit


def main():
    RDLogger.DisableLog('rdApp.*')
    nb,meta=builder.verified('kaggle_iter17_isomer','isomer')
    first,_=builder.verified('kaggle_first_isomer_533','first_533')
    # Use the validated signal cache only. The original first-place swap is absent.
    nb['cells'][-3]=first['cells'][-3]
    src=''.join(nb['cells'][-2]['source'])
    tag='try:\n    _isowork='
    check="    if not globals().get('IS_RERUN'):\n        _isoresult['fusion']"
    assert src.count(tag)==src.count(check)==1
    src=src.replace(tag,inspect.getsource(runner)+'\n'+inspect.getsource(apply_runner)+'\n'+tag)
    src=src.replace(check,"    _isoresult['runner']=apply_runner(_isowork,next(Path('/kaggle/input').rglob('lotus_structure_genus.parquet')),_pair_signal)\n"+check)
    assert 'first_isomer(' not in src
    compile(src,'runner','exec')
    nb['cells'][-2]['source']=src.splitlines(True)
    nb['cells'][-4]['source'].append('\n\nThe first guess stays fixed. A same-formula challenger from ranks 3 to 8 may replace the runner-up if it has a higher neural score and broader LOTUS genus coverage than both leaders. The score comparison applies to the runner-up only.')
    meta.update(id='varianceofx/casmi26-protected-runner-533',title='CASMI26 Protected Runner 533')
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw)<1048576
    audit=replay(''.join(json.loads(raw)['cells'][-2]['source']))
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(raw)
    (DEST/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    proof=dict(entry_sha256=hashlib.sha256(raw).hexdigest(),parent=59786600,panels=audit,bytes=len(raw))
    (OUT/'packaged_replay.json').write_text(json.dumps(proof,indent=2))


if __name__=='__main__':
    main()
