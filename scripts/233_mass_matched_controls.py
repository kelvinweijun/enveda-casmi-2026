"""Limit spectrum-swap donors to other identities with the same adduct set and mass within 10%."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from rdkit import RDLogger

audit=import_module('231_spectrum_swap_audit')
OUT=audit.OUT


def summarize(a):
    rng=np.random.default_rng(231)
    out=[]
    for group,g in a.groupby('cohort'):
        for col in ['measured','centered','neural','parent']:
            change=g[col+'_correct']-g.swapped_correct
            lo,hi=np.quantile(rng.choice(change.to_numpy(),(20000,len(g))).mean(axis=1),[.025,.975])
            out.append(dict(cohort=group,method=col,n=len(g),correct=g[col+'_correct'].sum(),
                            placebo=g.swapped_correct.mean(),accuracy=g[col+'_correct'].mean(),
                            difference=change.mean(),lo=lo,hi=hi))
    return pd.DataFrame(out)


def main():
    rows,ext=audit.inputs()
    bits=np.load(audit.EXT/'fp_bits.npy')
    inputs=json.loads((audit.D/'silver_dec14/availability/input.json').read_bytes())
    extra=[r for r in inputs if r['panel']=='mixed' and r['source'] not in audit.PATHS]
    known=[]
    q=pd.concat([pd.read_parquet(audit.D/s/'queries.parquet') for s in sorted(set(r['source'] for r in extra))])
    for r in extra:
        frame=q[q.molecule_id==r['mid']]
        r['mass']=float(frame.precursor_mz.median())
        r['mode']=tuple(sorted(set(frame.adduct)))
        with np.load(OUT/'controls/logits'/(r['mid']+'.npz')) as f:
            n=int(f['n'])
            v=f['views']
            known.append(.75*(v[:,:n].mean(axis=1)+v[:,n:].mean(axis=1)))
    rows+=extra
    z=np.concatenate([ext,np.stack(known)])
    ranks=pd.read_csv(OUT/'family_ranks.csv').set_index('mid')
    assert ranks.identity.nunique()==len(rows)==len({r['mid'] for r in rows})==369
    assert all(ranks.at[r['mid'],'lotus']==r['base'] for r in rows)
    d=pd.DataFrame([rec for i in range(len(rows)) for rec in audit.comparisons(i,rows,z,bits,.10)])
    assert d.worst_relative_mass.max()<=.10 and d.donors.min()>=8
    audit.OUT=OUT/'mass_matched'
    audit.OUT.mkdir(exist_ok=True)
    d.to_csv(audit.OUT/'pair_margins.csv',index=False)
    audit.evaluate(rows,d)
    for file in ('forced_choice','swap_ranks'):
        a=pd.read_csv(audit.OUT/(file+'.csv'))
        a['cohort']=a.mid.map(ranks.in_train).map({True:'known',False:'unseen'})
        assert a.cohort.notna().all()
        if file=='forced_choice':
            result=summarize(a)
            print(result.round(4).to_string(index=False))
            result.to_csv(audit.OUT/'forced_summary.csv',index=False)
        else:
            g=a.groupby(['cohort','slot','policy'])
            t=g.agg(n=('mid','size'),edits=('edit','sum'),wins=('win','sum'),losses=('loss','sum'),delta=('delta','mean'))
            t.to_csv(audit.OUT/'policies.csv')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=1):
        main()
