"""Append a listwise reordering of guesses 2-25 to either verified parent."""
from importlib import import_module
from pathlib import Path
import inspect
import json
import tempfile

import numpy as np
import pandas as pd

builder=import_module('179_build_formula_choice')
fit=builder.fit
pack=builder.pack
depth=import_module('181_test_neural_depth')
from casmi.neural_likelihood import shortlist_features,choice_order


def reorder_tail(parent,values,forms,weights):
    if len(parent)<3 or not all(forms):
        return parent
    features=shortlist_features(values,forms)
    if features is None:
        return parent
    order=choice_order(features,weights,threshold=np.inf,tail=True)
    if order[0]!=0 or sorted(order)!=list(range(len(parent))):
        raise ValueError('Unprotected first position or invalid permutation')
    return [parent[i] for i in order]


def apply_tail(root,state,libmax,formula,weights):
    table=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    audit=dict(molecules=len(table),scored=0,eligible=0,changed=0,changed_first=0,second=0)
    models=[state.get(k) or {} for k in ('_v10_out','_v9_out','_cp_out','_v11_out')]
    for i,mid in enumerate(table.molecule_id):
        parent=table.at[i,'smiles'].split(';')
        if len(parent)<3 or not all(model.get(mid) for model in models):
            continue
        values=np.array([[model[mid].get(s) for model in models] for s in parent],float)
        if not np.isfinite(values[0]).all() or np.isfinite(values).all(1).sum()<3:
            continue
        audit['scored']+=1
        if not float(libmax.get(mid,1.))<.825:
            continue
        audit['eligible']+=1
        result=reorder_tail(parent,values,[formula(s) for s in parent],weights)
        if result==parent:
            continue
        if result[0]!=parent[0] or sorted(result)!=sorted(parent):
            raise ValueError('Invalid tail')
        audit['changed']+=1
        audit['second']+=int(result[1]!=parent[1])
        audit['changed_first']+=int(result[0]!=parent[0])
        table.at[i,'smiles']=';'.join(result)
    if audit['changed']:
        tmp=root/'neural_tail.partial'
        table.to_csv(tmp,index=False)
        tmp.replace(root/'submission.csv')
    (root/'neural_tail_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def validate(nb,weights,formula_first):
    ns={'__name__':'c2_test'}
    exec(compile(''.join(nb['cells'][41]['source']),'parent','exec'),ns)
    state={k:{} for k in ns['_C2_NEURAL']}
    source=[]
    expected={}
    labels=pd.read_parquet(fit.project.DATA/'outside_pool/confirmation/truth.parquet')
    for mid,answer in labels.identity.items():
        r=json.loads((depth.OUT/(mid+'.json')).read_bytes())
        source.append(dict(molecule_id=mid,smiles=';'.join(r['smiles'])))
        for k,model in zip(state,fit.project.NAMES):
            state[k][mid]=dict(zip(r['smiles'],r['scores'][model]))
        expected[mid]=depth.evaluate(mid,answer,weights,'tail')['tail']
    df=pd.DataFrame(source)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        df.to_csv(root/'submission.csv',index=False)
        ns.update(ROOT=root,_C2_E160_STATE=state,LIB_MAX={m:.2 for m in df.molecule_id})
        if formula_first:
            exec(compile(''.join(nb['cells'][-2]['source']),'formula_choice','exec'),ns)
        before=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
        exec(compile(''.join(nb['cells'][-1]['source']),'neural_tail','exec'),ns)
        after=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
        assert before.molecule_id.equals(after.molecule_id)
        stats=json.loads((root/'neural_tail_audit.json').read_bytes())
        rows=[]
        for i,mid in enumerate(df.molecule_id):
            r=json.loads((depth.OUT/(mid+'.json')).read_bytes())
            lookup=dict(zip(r['smiles'],r['keys']))
            a,b=[d.smiles.iat[i].split(';') for d in (before,after)]
            assert sorted(a)==sorted(b) and a[0]==b[0]
            y=labels.at[mid,'identity']
            def rank(order):
                return next((i for i,s in enumerate(order,1) if lookup[s]==y),0)
            if formula_first and rank(b)!=expected[mid]:
                raise ValueError('Mismatch with earlier replay for '+mid)
            rows.append(dict(mid=mid,before=rank(a),after=rank(b)))
        metrics=pd.DataFrame(rows)
        stats['confirmation']=fit.bench.paired(metrics.before,metrics.after)
    return stats


def main():
    weights=json.loads((fit.OUT/'model.json').read_bytes())['weights']
    for formula_first in (False,True):
        parent=builder.DEST if formula_first else pack.PARENT
        metadata=json.loads((parent/'kernel-metadata.json').read_bytes())
        raw=(parent/metadata['code_file']).read_bytes()
        digest=(json.loads((fit.OUT/'packaged_replay.json').read_bytes())['entry_sha256']
                if formula_first else pack.PARENT_SHA)
        if pack.digest(raw)!=digest:
            raise ValueError('Parent digest changed')
        nb=json.loads(raw)
        code='import json, numpy as np, pandas as pd\nfrom pathlib import Path\n'
        if not formula_first:
            nb['cells'].append(dict(cell_type='markdown',metadata={},source=[
                '## Ranking guesses two through 25\nThe conditional model retains the first guess and reorders '
                'the remaining scored candidates at reference similarity below 0.825.\n\n'+builder.credits().split('\n\n',2)[2]]))
            code+='\n'.join(inspect.getsource(f) for f in (shortlist_features,choice_order))
        code+='\n'+'\n'.join(inspect.getsource(f) for f in (reorder_tail,apply_tail))
        code+='\n_tail_weights='+repr(weights)+'''\n_tail_root=Path(ROOT)
_tail_state=globals().get('_C2_E160_STATE') or {}
_tail_lib=_c2_libmax(str(_tail_root),globals())
print('Neural tail',apply_tail(_tail_root,_tail_state,_tail_lib,_c2_chem()[0],_tail_weights),flush=True)
'''
        nb['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True)))
        blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
        if len(blob)>=1048576:
            raise ValueError('Oversized notebook')
        audit=validate(json.loads(blob),weights,formula_first)
        slug='formula-tail' if formula_first else 'neural-tail'
        dest=pack.ROOT/('kaggle_'+slug.replace('-','_')+'_531')
        dest.mkdir(exist_ok=True)
        metadata.update(id='varianceofx/casmi26-'+slug+'-531',code_file='notebook.ipynb',
                        title='CASMI26 '+slug.replace('-',' ').title()+' 531',is_private=True,enable_internet=False)
        (dest/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')
        (dest/'notebook.ipynb').write_bytes(blob)
        audit.update(parent_sha256=digest,entry_sha256=pack.digest(blob))
        out=depth.OUT/slug
        out.mkdir(exist_ok=True)
        (out/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
        print(slug,audit['confirmation'],flush=True)


if __name__=='__main__':
    main()
