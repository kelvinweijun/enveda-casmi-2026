"""Attach a single outside-pool decision to the scored two-view notebook."""
from hashlib import sha256
from importlib import import_module
import inspect
import json
from pathlib import Path
import tempfile

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'kaggle_agreed_database_tail_531'
OUT=ROOT/'analog_research/conditional_search'
DEST=ROOT/'kaggle_outside_winner_531'
vote=import_module('153_build_agreed_tail_entry')
outside_winner=import_module('158_validate_outside_winner').outside_winner


def rerank_external(work,libmax,raw):
    df=pd.read_csv(work/'submission.csv',dtype=str,keep_default_na=False)
    stats=dict(molecules=len(df),scored_views=0,eligible_lists=0,changed_lists=0,changed_first=0)
    for i,mid in enumerate(df.molecule_id):
        rec=raw.get(mid,{})
        views=rec.get('rank_sources',{})
        if not views.get('library') or not views.get('documentation') or not rec.get('pc'):
            continue
        stats['scored_views']+=1
        if mid not in libmax or libmax[mid]>=.9:
            continue
        parent=df.at[i,'smiles'].split(';')
        if len(parent)<4:
            continue
        stats['eligible_lists']+=1
        outsider=connectivity(rec['pc'][0])
        if not outsider or outsider!=connectivity(parent[3]):
            continue
        keys=[connectivity(s) for s in parent[:4]]
        if len(set(keys))!=4 or not all(keys):
            continue
        top={k:[connectivity(views[k][0][1])] for k in ('library','documentation')}
        result=outside_winner(keys,**top,outsider=outsider,confidence=libmax[mid],slot=1)
        if result!=keys:
            order=[parent[keys.index(k)] for k in result]+parent[4:]
            if sorted(order)!=sorted(parent) or order[0]!=parent[3]:
                raise ValueError('Unexpected change to a database candidate')
            df.at[i,'smiles']=';'.join(order)
            stats['changed_lists']+=1
            stats['changed_first']+=1
    if stats['changed_lists']:
        tmp=work/'outside.partial'
        df.to_csv(tmp,index=False)
        tmp.replace(work/'submission.csv')
    (work/'outside_winner_audit.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    return stats


def main():
    src=(SOURCE/'notebook.ipynb').read_bytes()
    if sha256(src).hexdigest()!='a83d1bc4801ffe55b4011ce7f07918b503c084263d5c0dd84345b259a27768be':
        raise ValueError('Expected the exact source of submission 59704927')
    nb=json.loads(src)
    code=vote.final_cell()
    start=code.index('def agreed_tail(')
    end=code.index('_avwork=Path(ROOT)')
    code=(code[:start]+inspect.getsource(outside_winner)+'\n'+inspect.getsource(rerank_external)+'\n'
          +code[end:].replace('apply_votes(', 'rerank_external(').replace('Agreed database candidates','Outside winners'))
    nb['cells'][-1]['source']=code.splitlines(keepends=True)
    nb['cells'][-2]['source']=['## Outside-pool consensus\n',
        'Move the fourth guess to first only when it heads the outside list and both full-window searches, ',
        'with reference similarity below 0.90. All other candidates keep their relative order.']
    blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(blob)>=1048576:
        raise ValueError('Oversized notebook')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        original='CCN;CO;CCO;CCC;CCCC'
        ids=['supported','strong','different','internal','other_rank','short']
        cells=[original]*4+['CCC;CO;CCO;CCN;CCCC','CCN;CO']
        df=pd.DataFrame(dict(molecule_id=ids,smiles=cells))
        df.to_csv(root/'submission.csv',index=False)
        raw={k:dict(pc=['CO' if k=='internal' else 'CCC'],rank_sources=dict(
            library=[['a','CCC']],documentation=[['b','CO' if k=='different' else 'CCC']])) for k in ids}
        (root/'pc_lists.json').write_text(json.dumps(raw),encoding='utf8')
        lm={k:.95 if k=='strong' else .4 for k in ids}
        exec(compile(''.join(json.loads(blob)['cells'][-1]['source']),'outside_vote','exec'),
             {'ROOT':root,'IS_RERUN':True,'LIB_MAX':lm})
        result=pd.read_csv(root/'submission.csv')
        if result.smiles.tolist()!=['CCC;CCN;CO;CCO;CCCC',*cells[1:]]:
            raise ValueError('Outside winner fixture failed')
        audit=json.loads((root/'outside_winner_audit.json').read_bytes())
    meta=json.loads((SOURCE/'kernel-metadata.json').read_bytes())
    meta.update(id='varianceofx/casmi26-outside-winner-531',title='CASMI26 Outside Winner 531')
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(blob)
    (DEST/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    audit.update(entry_sha256=sha256(blob).hexdigest(),parent_sha256=sha256(src).hexdigest())
    (OUT/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
