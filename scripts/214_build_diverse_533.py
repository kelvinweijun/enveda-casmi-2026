"""Add one missing full-window PubChem candidate to the 0.533 submission."""
from importlib import import_module
from pathlib import Path
import inspect
import json
import tempfile

import pandas as pd
from rdkit import RDLogger

vote=import_module('153_build_agreed_tail_entry')
study=import_module('212_diverse_slot')
pack=vote.pack
ROOT=vote.ROOT
DATA=study.DATA
OUT=study.OUT
DEST=ROOT/'kaggle_diverse_slot_533'


def insert_document(work,libmax,raw):
    table=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    if list(table)!=['molecule_id','smiles'] or not table.molecule_id.is_unique:
        raise ValueError('Invalid parent rows')
    stats=dict(molecules=len(table),scored_views=0,eligible_lists=0,changed_lists=0,
               new_guesses=0,changed_first=0,protected=11)
    for i,(mid,cell) in enumerate(zip(table.molecule_id,table.smiles)):
        docs=raw.get(mid,{}).get('rank_sources',{}).get('documentation',[])
        if not docs:
            continue
        stats['scored_views']+=1
        if not libmax.get(mid,1.)<.80:
            continue
        parent=cell.split(';')
        if len(parent)<3 or len(parent)>25:
            continue
        stats['eligible_lists']+=1
        extra={}
        for _,s in docs[:3]:
            if s and ';' not in s and (k:=connectivity(s)):
                extra.setdefault(k,s)
        if not extra:
            continue
        keys=[connectivity(s) for s in parent]
        if not all(keys):
            continue
        k=propose(keys,list(extra),[],'doc3')
        if not k:
            continue
        order=(parent[:11]+[extra[k]]+parent[11:])[:25]
        if order[:min(11,len(parent))]!=parent[:11] or k in keys:
            raise ValueError('A protected rank changed or the proposal was redundant')
        table.at[i,'smiles']=';'.join(order)
        stats['new_guesses']+=1
        stats['changed_lists']+=1
    if stats['changed_lists']:
        tmp=work/'diverse.partial'
        table.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    (work/'agreed_database_audit.json').write_text(json.dumps(stats))
    return stats


def cell():
    template=vote.final_cell()
    funcs='\n'.join(inspect.getsource(fn) for fn in [study.propose,insert_document])
    return (template[:template.index('def agreed_tail(')]+funcs+'\n'+
            template[template.index('_avwork=Path(ROOT)'):].replace('apply_votes(','insert_document(')
            .replace('Agreed database candidates','Documented candidates at rank twelve'))


def replay(text):
    # Include every source-independent boundary case and real PubChem windows.
    records={}
    for name in ('prospective_natural_products','tims_reference_validation'):
        d=DATA/name
        anchors=json.loads((d/'anchors.json').read_bytes())
        labels=json.loads(next(d.glob('scorer_lists*')).read_bytes())
        for m in sorted(labels)[:5]:
            p=anchors[m]['observed'][:25]
            doc=json.loads((d/'database'/(m+'.json')).read_bytes())['ranks']['documentation'][:3]
            c=labels[m]['channels']
            k=study.propose(c['parent'],c['documentation'],[],'doc3')
            expected=(p[:11]+[doc[c['documentation'].index(k)]]+p[11:])[:25] if k else p
            records[m]=(p,doc,expected,.4)
    seq=['C'*j for j in range(1,26)]
    for key,L,lib,doc,expected in [
            ('full',25,.79,['C','CC','CO'],seq[:11]+['CO']+seq[11:24]),
            ('short',5,.4,['CO'],seq[:5]+['CO']),
            ('shield',25,.80,['CO'],seq),
            ('repeats',25,.1,['C','CC','CCC'],seq),
            ('unknown',25,1.,['CO'],seq),
            ('invalid',25,.5,['not-a-smiles'],seq)]:
        records[key]=(seq[:L],doc,expected,lib)
    with tempfile.TemporaryDirectory() as wd:
        work=Path(wd)
        raw={m:dict(rank_sources=dict(documentation=[['raw',s] for s in v[1]])) for m,v in records.items()}
        (work/'pc_lists.json').write_text(json.dumps(raw))
        path=work/'submission.csv'
        pd.DataFrame([(m,';'.join(v[0])) for m,v in records.items()],columns=['molecule_id','smiles']).to_csv(path,index=False)
        exec(compile(text,'doc_slot','exec'),{'ROOT':work,'LIB_MAX':{m:v[3] for m,v in records.items() if m!='unknown'},
                                              'IS_RERUN':True})
        rows=pd.read_csv(path,dtype=str).set_index('molecule_id')
        assert list(rows.index)==list(records)
        for m,v in records.items():
            assert rows.at[m,'smiles'].split(';')==v[2],m
        return json.loads((work/'agreed_database_audit.json').read_bytes())


def build():
    RDLogger.DisableLog('rdApp.*')
    dest=ROOT/'kaggle_iter17_isomer'
    source=(dest/'notebook.ipynb').read_bytes()
    assert pack.digest(source)==json.loads((DATA/'silver_dec13/isomer/packaged_replay.json').read_bytes())['entry_sha256']
    nb=json.loads(source)
    meta=json.loads((dest/'kernel-metadata.json').read_bytes())
    assert meta['is_private'] and not meta['enable_internet']
    patched=(vote.DEST/'notebook.ipynb').read_bytes()
    assert pack.digest(patched)==json.loads((vote.OUT/'packaged_replay.json').read_bytes())['entry_sha256']
    extra=json.loads(patched)
    _,_,a=pack.unpack(nb)
    _,_,b=pack.unpack(extra)
    assert [i for i,(x,y) in enumerate(zip(a['cells'],b['cells'],strict=True)) if x!=y]==[34]
    assert vote.patch_worker(''.join(a['cells'][34]['source']))==''.join(b['cells'][34]['source'])
    vote.verify_worker(a,b)
    nb['cells'][7]['source']=extra['cells'][7]['source']
    text=cell()
    nb['cells'].insert(-1,dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=text.splitlines(True)))
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw)<1048576
    result=replay(''.join(json.loads(raw)['cells'][-2]['source']))
    assert result['new_guesses']>=2
    meta.update(id='varianceofx/casmi26-diverse-slot-533',title='CASMI26 Diverse Slot 533')
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(raw)
    (DEST/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    result.update(entry_sha256=pack.digest(raw),bytes=len(raw),parent=59786600)
    (OUT/'packaged_replay.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    build()
