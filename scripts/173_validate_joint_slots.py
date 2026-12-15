"""Measure reserved main-pool positions when database candidates compete jointly."""
from importlib import import_module
import json
import pandas as pd

confirm=import_module('170_confirm_balanced_massbank')
from casmi.joint_slots import joint_slots

window=confirm.window
OUT=window.OUT/'slots'
POLICIES=['replace','retain','dense','alternate','sparse']


def test(mid,domain,answer,parent,joint,external,confidence):
    def rank(order):
        return next((i for i,k in enumerate(order,1) if k in answer),0)
    row=dict(mid=mid,domain=domain,parent=rank(parent))
    for policy in POLICIES:
        v=joint_slots(parent,joint,external,confidence,policy)
        row[policy]=rank(v)
        row[policy+'_edit']=v!=parent
        if v!=parent:
            assert len(set(v))==len(v)<=25
            if policy!='replace':
                assert v[0]==parent[0]
    return row


def main():
    OUT.mkdir(exist_ok=True)
    pool=set(pd.read_parquet(window.OUT/'pool_meta.parquet',columns=['key']).key)
    records=[]
    for stress in ('none','low_documentation','absent_from_database'):
        data=json.loads((window.DATA/'conditional_search'/('outsiders_'+stress+'.json')).read_bytes())
        for row in data:
            ch=row['channels']
            joint=ch['library']
            outside=set(joint)-pool
            if row['domain']=='structure_removed_from_pool':
                outside.update(row['truth'])
            records.append(test(row['molecule'],stress+'/'+row['domain'],row['truth'],ch['parent'],joint,
                                outside,row['library_max']))
    for domain,folder,sub in [('development',window.OUT,'external_replay'),('fresh',confirm.DEST,'predictions')]:
        table=pd.read_parquet(folder/'joint/ranks.parquet')
        for mid,r in table.iterrows():
            ch=json.loads((folder/sub/(mid+'.json')).read_bytes())
            parent=ch.get('orders',ch)['parent']
            joint=json.loads((folder/'joint'/(mid+'.json')).read_bytes())['combined']
            rec=test(mid,domain,[r.identity],parent,joint,set(joint)-pool,0.)
            rec['membership']='in' if r.in_pool else 'out'
            records.append(rec)
    df=pd.DataFrame(records)
    df.to_parquet(OUT/'ranks.parquet',index=False)
    report={}
    for label,group in [*df.groupby('domain'),*df.groupby('membership')]:
        stats={k:dict(**confirm.balanced.replay.gate.paired(group.parent,group[k]),edits=int(group[k+'_edit'].sum()))
               for k in POLICIES}
        print(label,[(k,round(v['delta'],4),v['wins'],v['losses']) for k,v in stats.items()])
        report[label]=stats
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
