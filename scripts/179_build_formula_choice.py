"""Place one neural challenger first only if it resolves a different formula."""
from importlib import import_module
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

fit=import_module('177_fit_neural_likelihood')
pack=import_module('132_build_pubchem_mass_entry')
from casmi.neural_likelihood import choice_order,shortlist_features

SLUG='varianceofx/casmi26-formula-choice-531'
DEST=pack.ROOT/'kaggle_formula_choice_531'
OUT=fit.OUT


def apply_formula_choice(root,state,libmax,formula,key,weights):
    table=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    audit=dict(molecules=len(table),scored=0,eligible=0,proposals=0,changed=0,same_formula=0)
    models=[state.get(k) or {} for k in ('_v10_out','_v9_out','_cp_out','_v11_out')]
    for i,mid in enumerate(table.molecule_id):
        parent=table.at[i,'smiles'].split(';')
        shortlist=parent[:12]
        if len(shortlist)<2 or not all(model.get(mid) for model in models):
            continue
        values=np.array([[model[mid].get(s) for model in models] for s in shortlist],float)
        forms=[formula(s) for s in shortlist]
        if not all(forms):
            continue
        features=shortlist_features(values,forms)
        if features is None:
            continue
        audit['scored']+=1
        challenger=choice_order(features,weights,threshold=1.)[0]
        if challenger and forms[challenger]!=forms[0]:
            audit['proposals']+=1
        if not float(libmax.get(mid,1.))<.825:
            continue
        audit['eligible']+=1
        if not challenger or forms[challenger]==forms[0]:
            continue
        old_id,new_id=key(parent[0]),key(parent[challenger])
        if not old_id or not new_id or old_id==new_id:
            continue
        result=[parent[challenger],*parent[:challenger],*parent[challenger+1:]]
        if sorted(result)!=sorted(parent) or result[1]!=parent[0] or result[12:]!=parent[12:]:
            raise ValueError('Unexpected change to the candidate list')
        audit['changed']+=1
        audit['same_formula']+=int(formula(result[0])==formula(parent[0]))
        table.at[i,'smiles']=';'.join(result)
    if audit['changed']:
        tmp=root/'formula_choice.partial'
        table.to_csv(tmp,index=False)
        tmp.replace(root/'submission.csv')
    (root/'formula_choice_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def credits():
    base=fit.project.DATA
    t=pd.read_parquet(base/'massbank_external_panel/truth.parquet')
    q=pd.read_parquet(base/'massbank_external_panel/queries.parquet')
    ids=q.loc[q.molecule_id.isin(t.index[t.license.eq('CC BY')]),'spectrum_id'].tolist()
    src=pd.read_parquet(base/'massbank_reference/spectra.parquet',filters=[('spectrum_id','in',ids)],
                        columns=['spectrum_id','authors','copyright','publication','license','is_casmi_subset'])
    if len(src)!=len(ids) or not src.license.eq('CC BY').all() or src.is_casmi_subset.any():
        raise ValueError('Unexpected annotation source')
    text=['## Formula choice from neural scores',
          'The added conditional model uses rank, four neural scores and their margins against competitors. '
          'The prior first guess moves to second only when a different formula wins by more than one logit '
          'and the library score is below 0.825. Existing candidates are preserved.',
          'The fitted coefficients use 37 shortlists containing a correct answer. The development pool '
          'used the [GNPS community libraries](https://gnps.ucsd.edu/ProteoSAFe/libraries.jsp) '
          '(CC0, excluding NIST14 matches) and the following [MassBank](https://massbank.eu/MassBank/) '
          'records marked CC BY. Spectra were transformed into scores for calibration. '
          'The notebook embeds only the coefficients. The model credits in the parent notebook apply.']
    for author,g in src.groupby('authors',dropna=False):
        links=', '.join(sorted(g.spectrum_id))
        attrs=' '.join(str(v) for k in ('copyright','publication') for v in g[k].dropna().unique())
        text.append(f'- {author}. {attrs} {links}')
    return '\n\n'.join(text)


def main():
    parent=json.loads((pack.PARENT/'kernel-metadata.json').read_bytes())
    src=(pack.PARENT/parent['code_file']).read_bytes()
    if pack.digest(src)!=pack.PARENT_SHA:
        raise ValueError('Expected the submitted 0.531 notebook')
    nb=json.loads(src)
    info=json.loads((OUT/'model.json').read_bytes())
    weights=info['weights']
    if len(weights)!=11 or info['training_lists']!=37:
        raise ValueError('Expected frozen coefficients')
    code='import json, numpy as np, pandas as pd\nfrom pathlib import Path\n'
    code+='\n'.join(inspect.getsource(f) for f in (shortlist_features,choice_order,apply_formula_choice))
    code+='\n_choice_weights='+repr(weights)+'''\n_choice_root=Path(ROOT)
_choice_state=globals().get('_C2_E160_STATE') or {}
_choice_lib=_c2_libmax(str(_choice_root),globals())
_choice_formula,_choice_key=_c2_chem()
print('Formula choice',apply_formula_choice(_choice_root,_choice_state,_choice_lib,
      _choice_formula,_choice_key,_choice_weights),flush=True)
'''
    nb['cells'].append(dict(cell_type='markdown',metadata={},source=credits().splitlines(keepends=True)))
    nb['cells'].append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=code.splitlines(keepends=True)))
    blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(blob)>=1048576 or json.loads(blob)['cells'][:-2]!=json.loads(src)['cells']:
        raise ValueError('Invalid notebook size or parent')
    ns={'__name__':'c2_test'}
    exec(compile(''.join(nb['cells'][41]['source']),'parent_helpers','exec'),ns)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        ids=['weak','strong','isomer','missing','silent','unknown']
        raw='CCO;CCN;CO;CCC'
        original=[raw,raw,'CCO;COC;CO;CCC',raw,raw,raw]
        pd.DataFrame(dict(molecule_id=ids,smiles=original)).to_csv(root/'submission.csv',index=False)
        state={}
        for model,v in zip(ns['_C2_NEURAL'],[.90,.89,9.,5.]):
            state[model]={m:{s:v if j==1 else 0. for j,s in enumerate(cell.split(';'))}
                          for m,cell in zip(ids,original) if m!='silent'}
        del state[ns['_C2_NEURAL'][0]]['missing']['CCN']
        ns.update(ROOT=root,_C2_E160_STATE=state,LIB_MAX={m:(.825 if m=='strong' else .2) for m in ids[:-1]})
        exec(compile(''.join(json.loads(blob)['cells'][-1]['source']),'choice','exec'),ns)
        out=pd.read_csv(root/'submission.csv')
        if out.smiles.tolist()!=['CCN;CCO;CO;CCC',*original[1:]]:
            raise ValueError('Formula fixture failed')
        audit=json.loads((root/'formula_choice_audit.json').read_bytes())
    DEST.mkdir(exist_ok=True)
    parent.update(id=SLUG,title='CASMI26 Formula Choice 531',code_file='notebook.ipynb',is_private=True,enable_internet=False)
    (DEST/'notebook.ipynb').write_bytes(blob)
    (DEST/'kernel-metadata.json').write_text(json.dumps(parent,indent=2)+'\n',encoding='utf8')
    audit.update(parent_sha256=pack.PARENT_SHA,entry_sha256=pack.digest(blob))
    (OUT/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
