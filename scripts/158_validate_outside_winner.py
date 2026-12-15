"""Measure the effect of moving a verified external database winner from fourth place."""
from importlib import import_module
from pathlib import Path
import json

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research/conditional_search'
paired=import_module('106_validate_reference_margins').paired


def outside_winner(parent,library,documentation,outsider,confidence,slot):
    if (confidence>=.9 or not outsider or len(parent)<4 or parent[3]!=outsider
            or library[:1]!=[outsider] or documentation[:1]!=[outsider] or outsider in parent[:3]):
        return parent
    return parent[:slot-1]+[outsider]+parent[slot-1:3]+parent[4:]


def main():
    report={}
    for stress in ('none','low_documentation','absent_from_database'):
        records=json.loads((DATA/('outsiders_'+stress+'.json')).read_bytes())
        control=json.loads((DATA/('native_'+stress+'.json')).read_bytes())
        if [{k:v for k,v in row.items() if k!='outsider'} for row in records]!=control:
            raise ValueError('Replay drifted from the original candidate lists')
        results=[]
        for r in records:
            ch=r['channels']
            def rank(order):
                return next((i for i,k in enumerate(order,1) if k in r['truth']),0)
            row=dict(domain=r['domain'],molecule=r['molecule'],parent=rank(ch['parent']))
            for key,slot in [('first',1),('second',2)]:
                new=outside_winner(**ch,outsider=r['outsider'],confidence=r['library_max'],slot=slot)
                row[key]=rank(new)
                row['edited']=new!=ch['parent']
            results.append(row)
        frame=pd.DataFrame(results)
        frame.to_parquet(DATA/('outside_winner_'+stress+'.parquet'),index=False)
        for name,g in frame.groupby('domain'):
            stats={k:paired(g.parent,g[k]) for k in ('first','second')}
            stats['edits']=int(g.edited.sum())
            report[stress+'_'+name]=stats
            print(stress,name,stats['edits'],[(k,round(stats[k]['delta'],5),stats[k]['wins'],stats[k]['losses'])
                                            for k in ('first','second')],flush=True)
    (DATA/'outside_winner_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
