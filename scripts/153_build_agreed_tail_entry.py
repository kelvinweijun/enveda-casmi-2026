"""Expose the full-pool top three from two search orders and admit one bounded tail change."""
from importlib import import_module
import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_mixture import agreed_tail
from casmi.scoring_identity import connectivity,scored_rank

pack=import_module('132_build_pubchem_mass_entry')
validation=import_module('151_validate_agreed_tails')
OUT=ROOT/'analog_research/catalogue_mixture'
DEST=ROOT/'kaggle_agreed_database_tail_531'
SLUG='varianceofx/casmi26-agreed-database-tail-531'


def rank_sources(key,smis,idx,combined,lsid,lpmid):
    documentation=.12*np.minimum(lsid,np.log(201.))+.30*np.minimum(lpmid,np.log(81.))
    output={}
    for tag,score in [('library',combined),('documentation',documentation)]:
        seen=set()
        top=[]
        for j in np.argsort(-score,kind='stable'):
            identity=key(int(j))
            if identity and identity not in seen:
                top.append([identity,smis[idx[j]]])
                seen.add(identity)
                if len(top)==3:
                    break
        output[tag]=top
    return output


def patch_worker(source):
    worker=pack.value(source,'V17_PATCH')
    anchor='    sc = zf + _lam * pop[idx]'
    injection=anchor+"""
    if use_pop and np.isscalar(_lam) and abs(float(_lam)-.15)<1.e-8:
        diag['rank_sources']=rank_sources(key,smis,idx,sc,np.asarray(window_priors['ls'],float)[idx],
                                         np.asarray(window_priors['lp'],float)[idx])
"""
    worker=pack.replace_once(worker,anchor,injection)+'\n'+inspect.getsource(rank_sources)
    runner=pack.replace_once(pack.value(source,'RUNNER'),' **extra[mid])'," rank_sources=d.get('rank_sources', {}), **extra[mid])")
    for text in (worker,runner):
        compile(text,'full_window_top_three','exec')
    return pack.set_value(pack.set_value(source,'V17_PATCH',worker),'RUNNER',runner)


def verify_worker(prior,new):
    before,previous=pack.fixture(pack.value(''.join(prior['cells'][34]['source']),'V17_PATCH'))
    after,actual=pack.fixture(pack.value(''.join(new['cells'][34]['source']),'V17_PATCH'),extra_functions=('rank_sources',))
    if before!=after or previous['promotion_evidence']!=actual['promotion_evidence']:
        raise ValueError('Exporting the two views affected the parent search')
    if any(result[0]!=['CO','CO'] or len(result)!=3 for result in actual['rank_sources'].values()):
        raise ValueError('The exported rankings lost the best in-pool database structure')


def apply_votes(work,libmax,raw):
    table=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    if list(table)!=['molecule_id','smiles'] or not table.molecule_id.is_unique:
        raise ValueError('The parent submission has an unexpected inventory')
    changed={}
    audit=dict(molecules=len(table),scored_views=0,eligible_lists=0,changed_lists=0,new_guesses=0,changed_first=0)
    for m,cell in zip(table.molecule_id,table.smiles):
        views=raw.get(m,{}).get('rank_sources',{})
        if not views.get('library') or not views.get('documentation'):
            continue
        audit['scored_views']+=1
        parent=cell.split(';')
        if m not in libmax or libmax[m]>=.9 or len(parent)<2:
            continue
        audit['eligible_lists']+=1
        lookup={k:s for tag in ('library','documentation') for k,s in views[tag] if k}
        channels={tag:[k for k,s in views[tag]] for tag in ('library','documentation')}
        if not (set(channels['library'])&set(channels['documentation'])):
            continue
        # Canonicalize emitted SMILES uniformly before comparing cross-engine memberships.
        common={s:connectivity(s) for s in lookup.values()}
        channels={tag:[common[s] for k,s in views[tag]] for tag in ('library','documentation')}
        lookup={common[s]:s for s in common if common[s]}
        if not ((set(channels['library'])&set(channels['documentation']))-{None}):
            continue
        keys=[connectivity(s) for s in parent]
        if not all(keys) or len(set(keys))!=len(keys):
            continue
        lookup.update(zip(keys,parent))
        result=agreed_tail(dict(parent=keys,**channels))
        if result==keys:
            continue
        order=[lookup[k] for k in result]
        if order[:2]!=parent[:2] or len(order)>25 or len(set(result)-set(keys))>1:
            raise ValueError('A database vote changed protected guesses or added multiple structures')
        changed[m]=';'.join(order)
        audit['new_guesses']+=int(bool(set(result)-set(keys)))
    if changed:
        table['smiles']=[changed.get(m,s) for m,s in zip(table.molecule_id,table.smiles)]
        partial=work/'submission.agreed.partial'
        table.to_csv(partial,index=False)
        partial.replace(work/'submission.csv')
    audit['changed_lists']=len(changed)
    (work/'agreed_database_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def final_cell():
    code="""import json
from pathlib import Path
from functools import lru_cache
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
TAUTOMERS=rdMolStandardize.TautomerEnumerator()
"""
    code+='\n\n'.join(inspect.getsource(f) for f in (connectivity,agreed_tail,apply_votes))
    code+="""
_avwork=Path(ROOT)
_avfile=_avwork/'pc_lists.json'
_avraw=json.loads(_avfile.read_bytes()) if _avfile.exists() else {}
_avevidence=_avwork/'frozen_candidate_evidence.parquet'
_avlm={}
if _avevidence.exists():
    _avt=pd.read_parquet(_avevidence,columns=['molecule_id','library_max'])
    _avlm={str(k):float(v) for k,v in _avt.groupby('molecule_id').library_max.max().items()}
for _avm,_avv in (globals().get('LIB_MAX') or {}).items():
    _avlm[str(_avm)]=max(float(_avv),_avlm.get(str(_avm),0.))
if globals().get('IS_RERUN') and (not _avfile.exists() or not _avlm):
    raise ValueError('Missing parent database or library evidence on the scoring rerun')
print('Agreed database candidates',apply_votes(_avwork,_avlm,_avraw),flush=True)
"""
    compile(code,'final_database_vote','exec')
    return code


def replay(cell):
    # Verify the same final cell on a real database/candidate merge from each source.
    records={}
    for name,data in validation.sources():
        if name not in ('GNPS','prospective'):
            continue
        # Early samples and every actual bounded edit exercise both unchanged and changed outputs.
        for i,(mid,(base,library,docs,answer)) in enumerate(data.items()):
            expected=validation.apply(base,library,docs)
            if len(base)>=2 and (i<6 or expected!=base):
                records[mid]=(base,library,docs,expected)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        pd.DataFrame([(m,';'.join(r[0])) for m,r in records.items()],columns=['molecule_id','smiles']).to_csv(path/'submission.csv',index=False)
        raw={m:dict(rank_sources={t:[[connectivity(s),s] for s in seq[:3]] for t,seq in
                     [('library',r[1]),('documentation',r[2])]}) for m,r in records.items()}
        (path/'pc_lists.json').write_text(json.dumps(raw),encoding='utf8')
        exec(compile(cell,'packaged_vote_replay','exec'),{'ROOT':path,'LIB_MAX':{m:.5 for m in records},'IS_RERUN':True})
        table=pd.read_csv(path/'submission.csv').set_index('molecule_id')
        if any(table.at[m,'smiles'].split(';')!=r[3] for m,r in records.items()):
            raise ValueError('Packaged database vote differs on an independently scored ranking')
        report=json.loads((path/'agreed_database_audit.json').read_bytes())
    if not report['changed_lists']:
        raise ValueError('The packaged fixture had no actual database edits')
    return report


def main():
    pack.build_entry({34:patch_worker},verify_worker,DEST,SLUG,'CASMI26 Agreed Database Tail 531')
    path=DEST/'notebook.ipynb'
    patched=json.loads(path.read_bytes())
    cell=final_cell()
    patched['cells']+=[dict(cell_type='markdown',id='agreed-tail-method',metadata={},source=[
        '## Supporting evidence for an additional database guess\n',
        'The final decision compares the best documented structures with the spectrum-ranked structures in the ',
        'same PubChem window. Both searches include the original library candidates. It preserves the first two ',
        'guesses and makes at most one change deeper in the list.']),
        dict(cell_type='code',id='agreed-tail-vote',metadata={},execution_count=None,outputs=[],source=cell.splitlines(keepends=True))]
    data=json.dumps(patched,ensure_ascii=False,separators=(',',':')).encode()
    if len(data)>=1048576:
        raise ValueError('Kaggle source size exceeded')
    report=replay(''.join(json.loads(data)['cells'][-1]['source']))
    path.write_bytes(data)
    report.update(entry_sha256=pack.digest(data),parent_sha256=pack.PARENT_SHA,bytes=len(data))
    (OUT/'packaged_replay.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Verified final scoring entry',report,flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
