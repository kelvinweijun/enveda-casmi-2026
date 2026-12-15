"""Package a constant-strength ablation learned on development data, leaving all leaders fixed."""
from importlib import import_module
import hashlib
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

val=import_module('192_validate_iter17_agreement')
control=import_module('184_build_iter17_control')


def rank(signal,k):
    v=-np.log1p(np.arange(len(signal)))+k*np.asarray(signal)
    return [0,*list(1+np.argsort(-v[1:],kind='stable'))]


def build():
    RDLogger.DisableLog('rdApp.*')
    table=pd.read_csv(val.OUT/'scale_control.csv')
    strength=round(float(table.loc[table.stage.eq('fit'),'scale'].mean()),2)
    print('Locked scale',strength,flush=True)
    raw=(control.OUT/'notebook.ipynb').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((control.DATA/'control/packaged_replay.json').read_bytes())['entry_sha256']
    meta=json.loads((control.OUT/'kernel-metadata.json').read_bytes())
    meta.update(id='varianceofx/casmi26-iter17-scaled',title='CASMI26 Iter17 Scaled')
    assert meta['is_private'] and not meta['enable_internet']
    nb=json.loads(raw)
    src=''.join(nb['cells'][-2]['source'])
    token='NEON17_W_LOG = 0.31'
    assert src.count(token)==1 and src.count('w_log=NEON17_W_LOG')==2
    src=src.replace(token,f'NEON17_W_LOG = {strength}  # Calibrated on 91 external lists')
    compile(src,'scaled','exec')
    nb['cells'][-2]['source']=src.splitlines(True)
    nb['cells'][-3]['source'].append('\n\nThe sole inference change is a constant scale of '+str(strength)+' on the combined neural signal. All first guesses and all candidates are preserved.')
    data=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(data)<1048576
    ns={'np':np}
    exec(next(z.strip() for z in src.splitlines() if z.startswith('NEON17_W_LOG =')),ns)
    w=ns['NEON17_W_LOG']
    assert w==strength
    outputs=json.loads((val.OUT/'GNPS_MassBank_confirmation/outputs.json').read_bytes())
    for r in outputs.values():
        assert r['order']==rank(r['signal'],.31)
        order=rank(r['signal'],w)
        assert order[0]==0 and sorted(order)==list(range(len(order)))
    reports={}
    raw_rows=[]
    for mid,stage,name,policy,y,x,s in val.rows():
        row=dict(mid=mid,stage=stage,name=name,policy=policy)
        for tag,k in [('parent',.31),('half',.5*(w+.31)),('scaled',w),('high',1.1*w)]:
            order=rank(s,k)
            row[tag]=order.index(y)+1 if y>=0 else 0
        raw_rows.append(row)
    t=pd.DataFrame(raw_rows)
    location=control.DATA/'scaled'
    location.mkdir(exist_ok=True)
    t.to_csv(location/'ranks.csv',index=False)
    labels=pd.concat([pd.read_parquet(val.replay.DATA/val.replay.FOLDERS[s]/'truth.parquet')
                      for s in ('GNPS','MassBank','confirmation')])
    joined=t.loc[t.policy.eq('fused')].join(labels[['identity','source_institution']],on='mid')
    assert joined.identity.notna().all()
    confirm=joined.loc[joined.stage.eq('confirmation')].copy()
    assert set(confirm.identity).isdisjoint(joined.loc[joined.stage.eq('fit'),'identity'])
    confirm['change']=1/confirm.scaled.replace(0,np.inf)-1/confirm.parent.replace(0,np.inf)
    by_source=confirm.groupby('source_institution').change.agg(['size','mean','sum'])
    by_source['delta_without_source']=(confirm.change.sum()-by_source['sum'])/(len(confirm)-by_source['size'])
    by_source.to_csv(location/'by_source.csv')
    for (policy,stage),g in t.groupby(['policy','stage']):
        report={tag:val.paired(g.parent,g[tag]) for tag in ('half','scaled','high')}
        reports[policy+'_'+stage]=report
        r=report['scaled']
        print(policy,stage,r['wins'],r['losses'],np.round([z['delta'] for z in report.values()],6),np.round(r['ci95'],6))
    out=control.ROOT/'kaggle_iter17_scaled'
    out.mkdir(exist_ok=True)
    (out/'notebook.ipynb').write_bytes(data)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    report=dict(entry_sha256=hashlib.sha256(data).hexdigest(),weight=w,verified=len(outputs),panels=reports)
    (location/'packaged_replay.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    build()
