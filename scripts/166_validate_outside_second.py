"""Test the same fourth-to-second move on measured spectra and simulated loss of pool coverage."""
from importlib import import_module
import json
import pandas as pd

replay=import_module('164_validate_external_outsiders')
OUT=replay.window.OUT/'backup'


def second(parent,library,outsider,confidence,depth=2):
    if (confidence>=.90 or not outsider or len(parent)<4 or parent[3]!=outsider or
            len(set(parent[:4]))!=4 or not all(parent[:4]) or
            (depth and outsider not in library[:depth])):
        return parent
    return [parent[0],parent[3],parent[1],parent[2],*parent[4:]]


def compare(mid,group,truth,parent,library,outsider,confidence):
    def rank(order):
        return next((i for i,k in enumerate(order,1) if k in truth),0)
    row=dict(molecule=mid,group=group,parent=rank(parent))
    for tag,depth in [('leader',1),('second',2),('unconditional',0)]:
        order=second(parent,library,outsider,confidence,depth)
        assert order[:1]==parent[:1] and sorted(order)==sorted(parent)
        row[tag]=rank(order)
        row[tag+'_edit']=order!=parent
    return row


def report(frame):
    return {tag:dict(**replay.gate.paired(frame.parent,frame[tag]),edits=int(frame[tag+'_edit'].sum()))
            for tag in ('leader','second','unconditional')}


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    for stress in ('none','low_documentation','absent_from_database'):
        for r in json.loads((replay.window.DATA/'conditional_search'/('outsiders_'+stress+'.json')).read_bytes()):
            ch=r['channels']
            records.append(compare(r['molecule'],stress+'/'+r['domain'],r['truth'],ch['parent'],
                                   ch['library'],r['outsider'],r['library_max']))
    truth=pd.concat([pd.read_parquet(replay.window.DATA/name/'truth.parquet') for name in
                    ('external_structure_benchmark','massbank_external_panel')])
    pool=set(pd.read_parquet(replay.window.OUT/'pool_meta.parquet',columns=['key']).key)
    for source,mid,_ in replay.window.inputs():
        path=replay.DEST/(mid+'.json')
        if not path.exists():
            continue
        r=json.loads(path.read_bytes())
        key=truth.at[mid,'identity']
        row=compare(mid,source,[key],r['orders']['parent'],r['library'],next(iter(r['outside']),None),0.)
        row['membership']='internal' if key in pool else 'external'
        records.append(row)
    frame=pd.DataFrame(records)
    ext=frame[frame.membership.notna()]
    stats={k:report(g) for k,g in [*frame.groupby('group'),*ext.groupby('membership'),('measured',ext)]}
    for k,m in stats.items():
        print(k,m['second']['n'],[(a,round(v['delta'],5),v['wins'],v['losses'],v['edits']) for a,v in m.items()])
    if len(ext)==len(truth):
        frame.to_parquet(OUT/'ranks.parquet',index=False)
        (OUT/'report.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    else:
        print('Partial preview only',len(ext),'of',len(truth))


if __name__=='__main__':
    main()
