"""Replay a fixed first-versus-second rule against strong original leaders."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

native=import_module('198_replay_native_first')
study=import_module('195_test_iter17_transfer')
from casmi.scoring_identity import scored_rank


def main():
    RDLogger.DisableLog('rdApp.*')
    records,links=native.inventory()
    scored=json.loads((native.fusion.OUT/'native_first/outputs.json').read_bytes())
    assert set(scored)=={mid for mid,r in records.items() if r['eligible']}
    answers=pd.read_parquet(native.four.DATA/'catalogue_engine_replay/confirmed.parquet')
    reports={}
    for panel in native.PANELS:
        items={m:r for m,r in records.items() if r['panel']==panel}
        orders={}
        for mid,r in items.items():
            orders[mid]=(study.scale.rank(scored[mid]['signal'],.87) if mid in scored
                         else list(range(len(r['ids']))))
        cohort=[(m,[items[m]['ids'][j] for j in order[:8]],0) for m,order in orders.items()]
        local={k:links.get(k,()) for _,keys,_ in cohort for k in keys}
        results=[]
        for (mid,top,_),votes in zip(cohort,study.bio.study.votes(cohort,local)):
            r=items[mid]
            order=orders[mid]
            sizes=[len(local[k]) for k in top]
            choice=study.bio.guarded(top,[r['forms'][i] for i in order[:8]],sizes,votes,'genus')
            final=[order[i] for i in choice]+order[8:]
            assert final[0]==0
            row=answers.loc[panel+'/'+r['key']]
            rank=int(row.parent_rank)
            before=final.index(rank-1)+1 if rank else 0
            promote=False
            if mid in scored:
                j=final[1]
                sig=scored[mid]['signal']
                promote=(r['forms'][0]==r['forms'][j] and r['degree'][j]>r['degree'][0]
                         and sig[j]>sig[0] and len(scored[mid]['jn4'])>0)
            after=before
            if promote:
                assert scored_rank([r['smiles'][k] for k in final],row.answer)==before
                final[0],final[1]=final[1],final[0]
                after=scored_rank([r['smiles'][k] for k in final],row.answer)
            results.append(dict(mid=mid,eligible=r['eligible'],promote=promote,library=r['library'],before=before,after=after))
        frame=pd.DataFrame(results)
        frame.to_csv(native.DEST/(panel+'_ranks.csv'),index=False)
        reports[panel]=dict(study.val.paired(frame.before,frame.after),eligible=int(frame.eligible.sum()),swaps=int(frame.promote.sum()))
        print(panel,reports[panel])
    (native.DEST/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
