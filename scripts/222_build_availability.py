"""Pin the supply and documentation rule to the scored Isomer Consensus parent."""
from importlib import import_module
from pathlib import Path
import tempfile
import inspect
import hashlib
import json
import pandas as pd
from rdkit import RDLogger

base=import_module('220_validate_supply')
builder=import_module('196_build_scaled_isomers')
DATA=builder.DATA
ROOT=builder.ROOT
OUT=base.OUT
DEST=ROOT/'kaggle_availability_533'


def select_index(forms,rows):
    if len(forms)<3 or not forms[1] or rows[1] is None:
        return 1
    vendors,pmid,lotus,mesh=rows[1]
    for j in range(2,min(8,len(forms))):
        if forms[j]!=forms[1] or rows[j] is None:
            continue
        v,p,l,m=rows[j]
        if v>=3*(vendors+1) and ((m>mesh and p>=pmid) or (l>lotus and p>pmid)):
            return j
    return 1


def apply_supply(work,pool_file,annotations,library):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    path=work/'submission.csv'
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    inputs={}
    wanted=set()
    for i,text in enumerate(df.smiles):
        seq=text.split(';')
        if len(seq)<3:
            continue
        mols=[Chem.MolFromSmiles(s) for s in seq[:8]]
        if any(m is None for m in mols):
            continue
        ids=[Chem.MolToInchiKey(m)[:14] for m in mols]
        forms=[CalcMolFormula(m) for m in mols]
        wanted.update(ids)
        inputs[i]=(seq,ids,forms)
    db=load_evidence(annotations,pool_file,wanted)
    eligible=changes=0
    for i,(seq,ids,forms) in inputs.items():
        if not library.get(df.molecule_id.iat[i],1.)<.8:
            continue
        eligible+=1
        j=select_index(forms,[db.get(k) for k in ids])
        if j==1:
            continue
        new=seq.copy()
        new[1],new[j]=new[j],new[1]
        if new[0]!=seq[0] or sorted(new)!=sorted(seq) or new[8:]!=seq[8:] or forms[1]!=forms[j]:
            raise ValueError('Invalid rank-two permutation')
        changes+=1
        df.at[i,'smiles']=';'.join(new)
    if changes:
        tmp=work/'availability.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(path)
    return dict(molecules=len(df),checked=len(inputs),matched=len(db),eligible=eligible,
                changes=changes,first_changes=0,formula_changes=0)


def apply_mounted(work):
    from pathlib import Path
    import pandas as pd
    assets=Path('/kaggle/input')
    pool_file=next(assets.rglob('casmi26-v2-pool/pool_meta.parquet'))
    annotations=next(p.parent for p in assets.rglob('pool_n_vendors.npy')
                     if 'casmi26-pubchem-popularity-prior' in str(p))
    lib={}
    path=work/'frozen_candidate_evidence.parquet'
    if path.is_file():
        t=pd.read_parquet(path,columns=['molecule_id','library_max'])
        lib={str(m):float(v) for m,v in t.groupby('molecule_id').library_max.max().items()}
    for m,v in (globals().get('LIB_MAX') or {}).items():
        lib[str(m)]=max(float(v),lib.get(str(m),0.))
    if not lib:
        raise ValueError('Reference strength missing')
    return apply_supply(work,pool_file,annotations,lib)


def replay(code):
    ns={}
    exec(compile(code.split('try:\n    _isowork=')[0],'supply','exec'),ns)
    pool_file=DATA.parent/'outside_pool/pool_meta.parquet'
    inputs=json.loads((OUT/'input.json').read_bytes())
    want={k for r in inputs for k in r['keys']}
    db=ns['load_evidence'](OUT,pool_file,want)
    expected=pd.read_csv(OUT/'ranks.csv').set_index(['panel','mid'])
    checks={}
    for r in inputs:
        j=ns['select_index'](r['forms'],[db.get(k) for k in r['keys']]) if r['lib']<.8 else 1
        assert expected.at[(r['panel'],r['mid']),'independent_from']==j+1
    hold=import_module('221_check_supply').holdout()
    reference=pd.read_csv(OUT/'additional.csv').set_index('mid')
    assert len(hold)==len(reference)==92
    with tempfile.TemporaryDirectory() as wd:
        work=Path(wd)
        path=work/'submission.csv'
        df=pd.DataFrame([(r['mid'],';'.join(r['seq'])) for r in hold],columns=['molecule_id','smiles'])
        df.to_csv(path,index=False)
        shield=ns['apply_supply'](work,pool_file,OUT,dict.fromkeys(df.molecule_id,.8))
        assert shield['changes']==0 and shield['eligible']==0
        check=ns['apply_supply'](work,pool_file,OUT,dict.fromkeys(df.molecule_id,.7))
        current=pd.read_csv(path,dtype=str,keep_default_na=False)
        assert current.molecule_id.equals(df.molecule_id)
        for i,r in enumerate(hold):
            seq=current.smiles.iat[i].split(';')
            target=reference.loc[r['mid']]
            assert (r['seq']!=seq)==bool(target.edited)
            if target.edited:
                assert import_module('221_check_supply').scored_rank(seq,r['truth'])==target.after
    return dict(checked=len(inputs),additional=check,shield=shield)


def main():
    RDLogger.DisableLog('rdApp.*')
    nb,meta=builder.verified('kaggle_iter17_isomer','isomer')
    src=''.join(nb['cells'][-2]['source'])
    tag='try:\n    _isowork='
    check="    if not globals().get('IS_RERUN'):\n        _isoresult['fusion']"
    assert src.count(tag)==src.count(check)==1
    functions='\n'.join(inspect.getsource(f) for f in (base.load_evidence,select_index,apply_supply,apply_mounted))
    src=src.replace(tag,"FIELDS=['n_vendors','lpmid','lotus_refs','lmesh']\n"+functions+'\n'+tag)
    src=src.replace(check,"    _isoresult['supply']=apply_mounted(_isowork)\n"+check)
    compile(src,'supply','exec')
    nb['cells'][-2]['source']=src.splitlines(True)
    nb['cells'][-4]['source'].append('\n\nA same-formula alternative may move to rank two with independent vendor and documentation support. First guesses and all reference matches at 0.80 or higher stay fixed.')
    meta.update(id='varianceofx/casmi26-availability-533',title='CASMI26 Availability 533')
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw)<1048576
    proof=replay(''.join(json.loads(raw)['cells'][-2]['source']))
    proof.update(entry_sha256=hashlib.sha256(raw).hexdigest(),parent=59786600,bytes=len(raw))
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(raw)
    (DEST/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    (OUT/'packaged_replay.json').write_text(json.dumps(proof,indent=2))
    print(proof,flush=True)


if __name__=='__main__':
    main()
