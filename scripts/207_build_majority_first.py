"""Build a conservative alternative and compare packaged promotion decisions with three replays."""
from importlib import import_module
from pathlib import Path
import hashlib
import inspect
import json
import tempfile
import numpy as np
import pandas as pd
from rdkit import RDLogger

risk=import_module('206_first_risk')
parent=risk.parent
DATA=parent.DATA
ROOT=parent.study.val.replay.ROOT


def majority_scores(top25,sig,mat):
    if mat.shape!=(len(top25),12) or not len(top25):
        return {}
    beat=mat>mat[0]
    selected=(beat[:,:8].sum(1)>4)&(beat[:,8:].sum(1)>2)
    selected[0]=True
    return {s:float(sig[i]) for i,s in enumerate(top25) if selected[i]}


def replay(nb):
    ns={'np':np}
    src=''.join(nb['cells'][-3]['source'])
    exec(src[src.index('def majority_scores('):src.index('_pair_signal={}')],ns)
    exec(''.join(nb['cells'][-2]['source']).split('try:\n    _isowork=')[0],ns)
    expected=pd.read_csv(risk.OUT/'swaps.csv')
    checks={}
    stress=json.loads((risk.stress.OUT/'inventory.json').read_bytes())
    old=json.loads((parent.native.DEST/'inventory.json').read_bytes())
    for panel,cases,links in risk.cases():
        signals={}
        rows=[]
        for mid,(_,_,_,r,idx,name) in cases.items():
            if r:
                sig=np.array(r['signal'])[idx]
                mat=np.array(r['scores'])[idx]
                seq=[r['smiles'][j] for j in idx]
                signals[mid]=ns['majority_scores'](seq,sig,mat)
                seq=[seq[j] for j in parent.study.scale.rank(sig,.31)]
            elif panel=='stress':
                seq=stress[mid]['smiles']
            else:
                seq=old[mid]['smiles']
            rows.append((mid,';'.join(seq)))
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            path=work/'submission.csv'
            pd.DataFrame(rows,columns=['molecule_id','smiles']).to_csv(path,index=False)
            lotus=DATA/'lotus_structure_genus.parquet'
            ns['apply_genus'](work,lotus)
            before=pd.read_csv(path,dtype=str)
            info=ns['first_isomer'](work,lotus,signals)
            after=pd.read_csv(path,dtype=str)
            assert before.molecule_id.equals(after.molecule_id)
            changed=before.smiles.ne(after.smiles)
            want=expected.loc[expected.panel.eq(panel)&expected.scale.eq(.31)&expected.majority,'mid']
            assert set(before.molecule_id[changed])==set(want)
            for s,t in zip(before.smiles[changed],after.smiles[changed]):
                v=s.split(';')
                assert t.split(';')==[v[1],v[0],*v[2:]]
            print(panel,info,flush=True)
            checks[panel]=info
    return checks


def main():
    RDLogger.DisableLog('rdApp.*')
    orig=ROOT/'kaggle_first_isomer_533'
    base=(orig/'notebook.ipynb').read_bytes()
    assert hashlib.sha256(base).hexdigest()==json.loads((DATA/'first_533/integrated/verified.json').read_bytes())['sha256']
    nb=json.loads(base)
    src=''.join(nb['cells'][-3]['source'])
    target='_pair_signal[mid]=dict(zip(top25,map(float,sig)))'
    assert src.count(target)==1
    src=inspect.getsource(majority_scores)+'\n'+src.replace(target,'_pair_signal[mid]=majority_scores(top25,sig,mat)')
    compile(src,'majority','exec')
    nb['cells'][-3]['source']=src.splitlines(True)
    nb['cells'][-4]['source'].append('\n\nThe challenger also has to beat rank one in at least five of eight new model scores and three of four original model scores.')
    meta=json.loads((orig/'kernel-metadata.json').read_bytes())
    meta.update(id='varianceofx/casmi26-majority-first-533',title='CASMI26 Majority First 533')
    data=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(data)<1048576 and meta['is_private'] and not meta['enable_internet']
    checks=replay(nb)
    dest=ROOT/'kaggle_majority_first_533'
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_bytes(data)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    location=DATA/'majority_533'
    location.mkdir(exist_ok=True)
    (location/'packaged_replay.json').write_text(json.dumps(dict(entry_sha256=hashlib.sha256(data).hexdigest(),
        checks=checks,parent=59786600),indent=2))


if __name__=='__main__':
    main()
