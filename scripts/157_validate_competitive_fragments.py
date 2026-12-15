"""Compare ordinary and isomer-specific fragment matches with a missing-reference control."""
from collections import defaultdict
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.chemistry import neutral_mass
from casmi.competitive_fragments import ARMS,aggregate,decide,prepare,scan_matches,score_scan
from casmi.scoring_identity import connectivity

DATA=ROOT/'analog_research'
OUT=DATA/'competitive_fragments'
PANEL=ROOT/'tools/_panel'
GNPS=DATA/'gnps_reference/gnps_cc0_trainschema.parquet'
bench=import_module('125_validate_analogue_fusion')
EXCLUDED_LIBRARIES={'GNPS-REFRAME-DRUG-CCS-LIBRARY','MSNLIB-POSITIVE','MSNLIB-NEGATIVE'}


def sources(mapping):
    panel=pd.read_parquet(PANEL/'panel.parquet').set_index('molecule')
    cols=['inchikey14','adduct','ionization_mode','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    q=pq.read_table(ROOT/'data_comp/train.parquet',columns=cols,filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas()
    q['molecule_id']=q.inchikey14.where(q.inchikey14.isin(panel.index),q.inchikey14.map(mapping))
    q['mass']=neutral_mass(q.precursor_mz.to_numpy(),q.adduct.to_numpy())
    agg=q.groupby('molecule_id').mass.agg(['size','median']).reindex(panel.index)
    if not np.array_equal(agg['size'],panel.n_spectra) or not np.allclose(agg['median'],panel.measured_neutral_mass,rtol=1.e-8):
        raise ValueError('The reconstructed natural-product queries differ from the published evaluation panel')
    cache=json.loads((DATA/'conditional_search/native_none.json').read_bytes())
    native=defaultdict(dict)
    for row in cache:
        native[row['molecule']][row['domain']]=row
    yield 'native',q,native
    external,labels=bench.retrieval.panels(True)
    for name,truth,anchors,ref in bench.sources(True):
        if name=='independent':
            yield name,external.loc[external.molecule_id.isin(truth.index)],{
                m:{name:dict(parent=s,truth=[truth[m]],library_max=ref.get(m,0.),smiles=True)}
                for m,s in anchors.items() if m in truth.index}
    for name,path in [('instrument','tims_reference_validation'),('prospective','prospective_natural_products')]:
        folder=DATA/path
        truth=pd.read_parquet(folder/'truth.parquet')
        anchors=json.loads((folder/'anchors.json').read_bytes())
        yield name,pd.read_parquet(folder/'queries.parquet'),{m:{name:dict(parent=anchors[m].get('observed',[]),
              truth=[s],library_max=0.,smiles=True)} for m,s in truth.normalized_smiles.items()}
    yield 'visible',pd.read_parquet(ROOT/'data_comp/test.parquet'),{}


def conditions(frame):
    result={}
    for mid,g in frame.groupby('molecule_id',sort=False):
        scans=[]
        seen=set()
        for r in g.itertuples():
            p=float(r.precursor_mz)
            if not np.isfinite(p):
                continue
            sample=prepare(r.ms2_mzs,r.ms2_normalized_intensities,p)
            if sample is None or sample[-1] in seen:
                continue
            seen.add(sample[-1])
            ev=np.asarray(r.collision_energy_ev,dtype=float).reshape(-1)
            energy=tuple(np.unique(np.round(ev[np.isfinite(ev)],1)))
            scans.append(((r.adduct,energy),p,sample))
        result[mid]=scans
    return result


def reference_bank(all_queries,mapping):
    masses=defaultdict(list)
    for scans in all_queries.values():
        for (adduct,_),p,_ in scans:
            masses[adduct].append(p)
    masses={k:np.sort(v) for k,v in masses.items()}
    refs=defaultdict(list)
    seen=set()
    cols=['library','inchikey14','normalized_smiles','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    for block in pq.ParquetFile(GNPS).iter_batches(batch_size=8192,columns=cols,use_threads=False):
        p=block['precursor_mz'].to_numpy(zero_copy_only=False)
        a=block['adduct'].to_numpy(zero_copy_only=False)
        usable=~np.isin(block['library'].to_numpy(zero_copy_only=False),list(EXCLUDED_LIBRARIES))&np.isfinite(p)
        take=np.zeros(len(p),dtype=bool)
        for adduct,query in masses.items():
            at=np.flatnonzero(usable&(a==adduct))
            z=p[at]
            eps=np.maximum(.003,z*12.1e-6)
            take[at]=np.searchsorted(query,z+eps,'right')>np.searchsorted(query,z-eps,'left')
        for r in block.take(np.flatnonzero(take)).to_pandas().itertuples():
            key=mapping.get(r.inchikey14) or connectivity(r.normalized_smiles)
            if not key or pd.isna(key):
                continue
            sample=prepare(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz)
            if sample is None:
                continue
            unique=(r.adduct,key,sample[-1])
            if unique in seen:
                continue
            seen.add(unique)
            refs[r.adduct].append((r.precursor_mz,(key,*sample)))
    answer={}
    for adduct,values in refs.items():
        values.sort(key=lambda x:x[0])
        answer[adduct]=(np.array([p for p,_ in values]),[ref for _,ref in values])
    return answer


def match_conditions(scans,refs):
    copies={s[-1] for _,_,s in scans}
    matches=defaultdict(list)
    for condition,p,sample in scans:
        if condition[0] not in refs:
            continue
        mass,bank=refs[condition[0]]
        tol=max(.003,p*12.e-6)
        a,b=np.searchsorted(mass,p-tol),np.searchsorted(mass,p+tol,'right')
        matches[condition].append(scan_matches(sample,bank[a:b],copies))
    return matches


def collapse(matches,exclude):
    scans=[]
    for observations in matches.values():
        condition={}
        for m in observations:
            for k,(score,count) in score_scan(m,exclude).items():
                if k in condition:
                    old,peaks=condition[k]
                    count=np.where(old>score,peaks,np.where(old==score,np.maximum(peaks,count),count))
                    score=np.maximum(old,score)
                condition[k]=score,count
        scans.append(condition)
    return aggregate(scans)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ids=pd.read_parquet(PANEL/'casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key']).drop_duplicates('inchikey14')
    mapping=dict(zip(ids.inchikey14,ids.scorer_key))
    @lru_cache(maxsize=35000)
    def key_of(smiles):
        mol=Chem.MolFromSmiles(smiles)
        return mapping.get(Chem.MolToInchiKey(mol)[:14]) or connectivity(smiles) if mol is not None else None
    panels={}
    truth={}
    allq={}
    for name,q,records in sources(mapping):
        groups=conditions(q)
        panels[name]=groups
        truth[name]=records
        allq.update({(name,k):v for k,v in groups.items()})
    refs=reference_bank(allq,mapping)
    counts={k:len(bank) for k,(_,bank) in refs.items()}
    print('Reference spectra in query windows',sum(counts.values()),flush=True)
    report=dict(reference_scans=counts,excluded_reference_sublibraries=sorted(EXCLUDED_LIBRARIES),panels={})
    for name,queries in panels.items():
        rows=defaultdict(list)
        observed=[]
        for mid,scans in queries.items():
            matches=match_conditions(scans,refs)
            records=truth[name].get(mid,{})
            raw=next(iter(records.values()),{})
            keys={key_of(s) for s in raw['truth']} if raw.get('smiles') else set(raw.get('truth',[]))
            remove=keys-{None}
            for scenario,exclude in [('complete',()),('removed',remove)]:
                if scenario=='removed' and not remove:
                    continue
                scores=collapse(matches,exclude)
                orders={arm:decide(scores,arm) for arm in ARMS}
                if name=='visible':
                    observed.append(dict(molecule=mid,**{arm:v[1] for arm,v in orders.items()}))
                for domain,r in records.items():
                    parent=list(map(key_of,r['parent'])) if r.get('smiles') else r['channels']['parent']
                    def rank(order):
                        return next((i for i,k in enumerate(order[:25],1) if k in keys),0)
                    rec=dict(molecule=mid,parent=rank(parent),available=len(scores))
                    for arm,(order,proposal) in orders.items():
                        rec[arm+'_alone']=rank(order)
                        rec[arm+'_first']=bool(proposal) and proposal in keys
                        rec[arm+'_calls']=bool(proposal)
                        for gate in ('head','near'):
                            use=(proposal and r['library_max']<.9 and (gate=='head' or proposal in parent[1:4]))
                            alt=[proposal,*[k for k in parent if k!=proposal]][:25] if use else parent
                            rec[arm+'_'+gate]=rank(alt)
                            rec[arm+'_'+gate+'_edits']=alt[:1]!=parent[:1]
                    rows[domain,scenario].append(rec)
        if name=='visible':
            frame=pd.DataFrame(observed).set_index('molecule')
            frame.to_parquet(OUT/'visible_reference_calls.parquet')
            report['panels'][name]={k:int(frame[k].notna().sum()) for k in ARMS}
        for (domain,scenario),records in rows.items():
            frame=pd.DataFrame(records).set_index('molecule')
            label=name+'_'+domain+'_'+scenario
            frame.to_parquet(OUT/(label+'.parquet'))
            stats={}
            for arm in ARMS:
                stats[arm]=dict(calls=int(frame[arm+'_calls'].sum()),correct_calls=int(frame[arm+'_first'].sum()),
                    alone=bench.paired(frame.parent,frame[arm+'_alone']),
                    head=dict(bench.paired(frame.parent,frame[arm+'_head']),edits=int(frame[arm+'_head_edits'].sum())),
                    near=dict(bench.paired(frame.parent,frame[arm+'_near']),edits=int(frame[arm+'_near_edits'].sum())))
            stats['specific_vs_cosine']=bench.paired(frame.cosine_alone,frame.specific_alone)
            stats['specific_vs_permuted']=bench.paired(frame.permuted_alone,frame.specific_alone)
            report['panels'][label]=stats
            print(label,len(frame),stats['specific']['calls'],stats['specific']['correct_calls'],
                  round(stats['specific']['head']['delta'],5),round(stats['specific']['near']['delta'],5),flush=True)
        tmp=OUT/'report.partial'
        tmp.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        tmp.replace(OUT/'report.json')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
