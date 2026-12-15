"""Run the notebook's actual postprocessor on held-out scores and check every decision."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import pandas as pd

builder=import_module('179_build_formula_choice')
bench=import_module('178_compare_post_neural')
fit=builder.fit


def main():
    src=(builder.DEST/'notebook.ipynb').read_bytes()
    model=json.loads((fit.OUT/'model.json').read_bytes())
    if builder.pack.digest(src)!=json.loads((fit.OUT/'packaged_replay.json').read_bytes())['entry_sha256']:
        raise ValueError('Notebook digest mismatch')
    nb=json.loads(src)
    ns={'__name__':'c2_test'}
    exec(compile(''.join(nb['cells'][41]['source']),'helpers','exec'),ns)
    rows=[]
    state={k:{} for k in ns['_C2_NEURAL']}
    expected={}
    lib={}
    answers={}
    for label in ('confirmation',*fit.project.KNOWN):
        truth=pd.read_parquet(fit.project.DATA/fit.FOLDERS[label]/'truth.parquet')
        if set(model['development']).intersection(truth.identity):
            raise ValueError('Fitted labels leaked into the replay')
        for mid,answer in truth.identity.items():
            item=json.loads((fit.project.OUT/(mid+'.json')).read_bytes())
            if not item['keys']:
                continue
            check=bench.evaluate(item,answer,model['weights'],'tail')
            rows.append(dict(molecule_id=mid,smiles=';'.join(item['smiles'])))
            for k,m in zip(ns['_C2_NEURAL'],fit.project.NAMES):
                state[k][mid]=dict(zip(item['smiles'],item['scores'][m]))
            lib[mid]=.0
            expected[mid]=(check['choice_formula_edit'],check['choice_formula'])
            answers[mid]=(answer,dict(zip(item['smiles'],item['keys'])))
    frame=pd.DataFrame(rows)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        frame.to_csv(root/'submission.csv',index=False)
        ns.update(ROOT=root,_C2_E160_STATE=state,LIB_MAX=lib)
        exec(compile(''.join(nb['cells'][-1]['source']),'choice','exec'),ns)
        change=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
        audit=json.loads((root/'formula_choice_audit.json').read_bytes())
        assert change.molecule_id.tolist()==frame.molecule_id.tolist()
        for idx,mid in enumerate(change.molecule_id):
            y,lookup=answers[mid]
            candidates=change.smiles.iat[idx].split(';')
            assert sorted(candidates)==sorted(frame.smiles.iat[idx].split(';'))
            keys=[lookup[s] for s in candidates]
            rank=keys.index(y)+1 if y in keys else 0
            if (int(change.smiles.iat[idx]!=frame.smiles.iat[idx]),rank)!=expected[mid]:
                raise ValueError('Mismatch for '+mid)
    audit.update(matched_rows=len(frame),sha256=builder.pack.digest(src))
    (fit.OUT/'packaged_windows.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print('Verified replay',len(frame),'lists')


if __name__=='__main__':
    main()
