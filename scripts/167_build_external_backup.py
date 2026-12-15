"""Back up the first guess with the outside-pool leader of the complete database search."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import inspect
import json
import tempfile

import pandas as pd

previous=import_module('159_build_outside_winner')
evaluation=import_module('166_validate_outside_second')
second=evaluation.second
DEST=previous.ROOT/'kaggle_database_backup_531'


def apply_backup(work,libmax,raw):
    df=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    audit=dict(molecules=len(df),scored_views=0,eligible_lists=0,changed_lists=0,changed_first=0)
    for i,mid in enumerate(df.molecule_id):
        rec=raw.get(mid,{})
        ranked=rec.get('rank_sources',{}).get('library',[])
        if not ranked or not rec.get('pc'):
            continue
        audit['scored_views']+=1
        parent=df.at[i,'smiles'].split(';')
        if len(parent)<4 or not float(libmax.get(mid,1.))<.90:
            continue
        audit['eligible_lists']+=1
        outsider=connectivity(rec['pc'][0])
        if not outsider or outsider!=connectivity(parent[3]):
            continue
        keys=[connectivity(s) for s in parent[:4]]
        new=second(keys,[connectivity(ranked[0][1])],outsider,libmax[mid],depth=1)
        if new==keys:
            continue
        order=[parent[keys.index(k)] for k in new]+parent[4:]
        if order!=[parent[0],parent[3],parent[1],parent[2],*parent[4:]]:
            raise ValueError('Only position four may move to second')
        df.at[i,'smiles']=';'.join(order)
        audit['changed_lists']+=1
        audit['changed_first']+=int(parent[0]!=order[0])
    if audit['changed_lists']:
        tmp=work/'backup.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    (work/'database_backup_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def main():
    src=(previous.SOURCE/'notebook.ipynb').read_bytes()
    if sha256(src).hexdigest()!='a83d1bc4801ffe55b4011ce7f07918b503c084263d5c0dd84345b259a27768be':
        raise ValueError('Parent mismatch')
    nb=json.loads(src)
    code=previous.vote.final_cell()
    prefix=code[:code.index('def agreed_tail(')]
    suffix=code[code.index('_avwork=Path(ROOT)'):].replace('apply_votes(','apply_backup(')
    code=prefix+inspect.getsource(second)+'\n'+inspect.getsource(apply_backup)+'\n'+suffix
    nb['cells'][-1]['source']=code.replace('Agreed database candidates','Database backup').splitlines(keepends=True)
    nb['cells'][-2]['source']=['## Database backup\n','Keep the original first guess. Move the fourth guess to second '
        'only when it wins both the unrestricted and outside-pool searches and reference similarity is below 0.90.']
    blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(blob)>=1048576:
        raise ValueError('Notebook too large')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        ids=['yes','strong','other_leader','other_outsider','missing','short','duplicate','no_confidence']
        original='CCN;CO;CCO;CCC;CCCC'
        cells=[original]*5+['CCN;CO','CCN;CO;CCN;CCC;CCCC',original]
        pd.DataFrame(dict(molecule_id=ids,smiles=cells)).to_csv(root/'submission.csv',index=False)
        raw={k:dict(pc=['CO' if k=='other_outsider' else 'CCC'],rank_sources=dict(
            library=[['a','CO' if k=='other_leader' else 'CCC']],documentation=[['b','CO']]))
            for k in ids if k!='missing'}
        (root/'pc_lists.json').write_text(json.dumps(raw),encoding='utf8')
        lm={k:.90 if k=='strong' else .4 for k in ids[:-1]}
        exec(compile(''.join(json.loads(blob)['cells'][-1]['source']),'backup','exec'),
             {'ROOT':root,'IS_RERUN':True,'LIB_MAX':lm})
        result=pd.read_csv(root/'submission.csv')
        if result.smiles.tolist()!=['CCN;CCC;CO;CCO;CCCC',*cells[1:]]:
            raise ValueError('Database backup fixture failed')
        audit=json.loads((root/'database_backup_audit.json').read_bytes())
    meta=json.loads((previous.SOURCE/'kernel-metadata.json').read_bytes())
    meta.update(id='varianceofx/casmi26-database-backup-531',title='CASMI26 Database Backup 531')
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(blob)
    (DEST/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    audit.update(entry_sha256=sha256(blob).hexdigest(),parent_sha256=sha256(src).hexdigest())
    evaluation.OUT.mkdir(exist_ok=True)
    (evaluation.OUT/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
