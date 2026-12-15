"""Assess fixed independent corroboration requirements for a proposed first-place swap."""
from importlib import import_module
import json
import pandas as pd
import numpy as np
from rdkit import RDLogger

parent=import_module('202_compare_first_parents')
stress=import_module('204_first_false_promotion')
OUT=parent.DATA/'first_risk'


def cases():
    yield from parent.panels()
    records,links=stress.freeze()
    outputs=json.loads((stress.fusion.OUT/'native_stress/outputs.json').read_bytes())
    overlap=set(pd.read_csv(stress.OUT/'ranks.csv').query('overlap').mid)
    items={m:(r['forms'],r['ids'],r['keys'].index(m) if m in r['keys'] else -1,outputs.get(m),
              list(range(len(r['keys']))),'overlap' if m in overlap else 'distinct') for m,r in records.items()}
    yield 'stress',items,links


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    all_rows=[]
    for panel,items,links in cases():
        for scale in (.31,.87):
            result=parent.score(items,links,scale)
            for mid,row in result.items():
                flags=dict(direct=False,both=False,new_only=False,majority=False,both_vote=False)
                b=row['pair']
                if b>=0:
                    a=row['order'][0]
                    r=items[mid][3]
                    margin=np.asarray(r['scores'][b])-np.asarray(r['scores'][a])
                    assert len(margin)==12
                    new=r['self_score'][b]>r['self_score'][a]
                    old=r['jn4'][b]>r['jn4'][a]
                    majority=(margin[:8]>0).sum()>4 and (margin[8:]>0).sum()>2
                    flags=dict(direct=True,both=new and old,new_only=new,majority=majority,
                               both_vote=majority and new and old)
                all_rows.append(dict(mid=mid,panel=panel,source=row['source'],scale=scale,
                                     before=row['before'],**flags))
    df=pd.DataFrame(all_rows)
    df.to_csv(OUT/'swaps.csv',index=False)
    scores={}
    for (scale,panel),g in df.groupby(['scale','panel']):
        scores[f'{scale}/{panel}']={}
        for tag in flags:
            after=g.before.where(~(g[tag]&g.before.isin([1,2])),3-g.before)
            metrics=parent.study.val.paired(g.before,after)
            metrics['edits']=int(g[tag].sum())
            scores[f'{scale}/{panel}'][tag]=metrics
        print(scale,panel,' '.join(f"{k} {v['edits']}:{v['wins']}/{v['losses']}" for k,v in scores[f'{scale}/{panel}'].items()))
    (OUT/'report.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    main()
