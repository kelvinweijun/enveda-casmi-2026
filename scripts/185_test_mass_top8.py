"""Compare the published MASS-TOP8 and stricter independent-scan variants on fixed lists.

Source https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-lead
The public code treats a single observed ion as spread zero. Separate that case.
"""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

replay = import_module('118_validate_mass_calibration')
native = import_module('157_validate_competitive_fragments')
from casmi.chemistry import formula_mass
from casmi.scoring_identity import scored_rank

OUT = replay.DATA/'silver_dec13'
SHIFT = {'[M+H]+':1.007276,'[M-H]-':-1.007276,'[M+Na]+':22.989218,
         '[M+NH4]+':18.033823,'[M+K]+':38.963158,'[M+CH2O2-H]-':44.998201,'[M+Cl]-':34.969402}


def observed(q):
    m = q.precursor_mz.astype(float) - q.adduct.astype(str).map(SHIFT)
    m = m.where(np.isfinite(m) & (m>50))
    return {key:g.dropna().to_numpy() for key,g in m.groupby(q.molecule_id)}


def order(masses, scans, lib, arm):
    order = list(range(len(masses)))
    if len(scans)==0 or len(order)<2:
        return order
    median = np.median(scans)
    d = abs((np.asarray(masses)-median)/median*1e6+1.5)
    agree = np.ptp(scans)/scans.mean()*1e6 <= 5
    if (arm=='lead' or (arm=='repeat' and len(scans)>=2)) and agree and lib<.90 and d[0]>7:
        for j in range(1,min(4,len(order))):
            if d[j]<=3:
                order[0],order[j]=order[j],order[0]
                break
    order[1:8]=sorted(order[1:8],key=lambda i: not d[i]<=7)
    return order


def measure(name, mid, masses, scans, base, lib=np.nan):
    row=dict(panel=name,mid=mid,base=base)
    for arm in ['tail','lead','repeat']:
        o=order(masses,scans,lib,arm)
        row[arm]=o.index(base-1)+1 if 0<base<=len(o) else base
        row[arm+'_changed']=o!=list(range(len(o)))
        row[arm+'_first']=bool(o and o[0]!=0)
    return row


def panels():
    ids=pd.read_parquet(native.PANEL/'casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key'])
    _,q,_=next(native.sources(dict(zip(ids.inchikey14,ids.scorer_key))))
    obs=observed(q)
    d=pd.read_parquet(native.PANEL/'main_candidates.parquet')
    d=d.loc[d['rank'].le(25) & d.scenario.ne('structure_removed_from_pool')].sort_values('rank')
    for (name,mid),g in d.groupby(['scenario','molecule'],observed=True):
        assert list(g['rank'])==list(range(1,len(g)+1))
        hits=g.loc[g.is_truth.astype(bool),'rank']
        yield measure(name,mid,g.formula.map(formula_mass).to_numpy(),obs[mid],
                      int(hits.min()) if len(hits) else 0,float(g.lib_max.max()))
    for name,q,parent,labels in replay.panels():
        obs=observed(q)
        for mid,s in labels.items():
            seq=parent[mid][:25]
            mass=[Descriptors.ExactMolWt(m) if (m:=Chem.MolFromSmiles(x)) is not None else np.nan
                  for x in seq[:8]]
            yield measure(name,mid,mass,obs.get(mid,[]),scored_rank(seq,s))


def main():
    RDLogger.DisableLog('rdApp.*')
    data=pd.DataFrame(panels())
    data.to_csv(OUT/'mass_replay.csv',index=False)
    results={}
    for name,g in data.groupby('panel'):
        results[name]={}
        for arm in (['tail','lead','repeat'] if name.startswith(('reference_in_','structure_in_')) else ['tail']):
            metrics=replay.paired(g.base,g[arm])
            metrics.update(changed=int(g[arm+'_changed'].sum()),swaps=int(g[arm+'_first'].sum()))
            results[name][arm]=metrics
            print(name,arm,len(g),metrics['changed'],metrics['swaps'],metrics['wins'],metrics['losses'],
                  round(metrics['delta'],6),np.round(metrics['ci95'],5))
    (OUT/'mass_replay.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
