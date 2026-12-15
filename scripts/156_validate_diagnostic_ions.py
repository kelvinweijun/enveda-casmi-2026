"""Calibrate characteristic fragment evidence on timsTOF spectra and test its ranking utility."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger
from scipy.stats import beta

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.diagnostic_ions import MOTIFS,aggregate,evidence,measure,motif_values
from casmi.isomer_disagreement import donor_spectra,formula
from casmi.scoring_identity import scored_rank

DATA=ROOT/'analog_research'
OUT=DATA/'diagnostic_ions'
bench=import_module('125_validate_analogue_fusion')


def fingerprint(row):
    digest=sha256(str(row.adduct).encode())
    for values in (row.ms2_mzs,row.ms2_normalized_intensities):
        digest.update(np.asarray(values,dtype='<f4').tobytes())
    return digest.digest()[:16]


def features(frame,distinct=False):
    bank=defaultdict(list)
    seen=set()
    unique=frame.drop_duplicates(['molecule_id','spectrum_id']) if 'spectrum_id' in frame else frame
    for r in unique.itertuples():
        if distinct:
            marker=(r.molecule_id,fingerprint(r))
            if marker in seen:
                continue
            seen.add(marker)
        bank[r.molecule_id].append(measure(r.adduct,r.precursor_mz,r.ms2_mzs,r.ms2_normalized_intensities))
    return {k:aggregate(v) for k,v in bank.items()}


def holdout_formulas():
    files=('targetmol_holdout','massbank_external_panel','external_structure_benchmark',
           'prospective_natural_products','tims_reference_validation')
    smis=pd.concat([pd.read_parquet(DATA/d/'truth.parquet').normalized_smiles for d in files]+[
        pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet').answer])
    return {formula(s) for s in smis}


def training(library=False):
    path=OUT/('public_library_scans.parquet' if library else 'calibration_scans.parquet')
    if path.exists():
        return pd.read_parquet(path)
    held=holdout_formulas()
    if library:
        mapping=pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                                columns=['inchikey14','identity_group','smiles','formula']).drop_duplicates('inchikey14')
        selected=pd.read_parquet(DATA/'diagnostic_fingerprints/fitted_identities.parquet').rename_axis('row').reset_index()
        records=selected.merge(mapping,on=['inchikey14','identity_group'],validate='many_to_one').rename(
            columns={'inchikey14':'molecule_id','identity_group':'group'}).set_index('row').sort_index()
        if len(records)!=len(selected):
            raise ValueError('A measured public spectrum lost its structural identity')
        records=records.loc[~records.group.isin(training().index)&~records.formula.isin(held)]
        src=pq.read_table(ROOT/'data_comp/train.parquet',columns=['ingest_lib']).take(records.index.to_numpy()).to_pandas()
        records['source']=src.ingest_lib.to_numpy()
        records=records.loc[records.source.eq(records.groupby('group').source.transform('first'))]
    else:
        selection=pd.read_parquet(DATA/'energy_contrasts/selected_pairs.parquet')
        selection=selection.loc[~selection.formula.isin(held)]
        records=(selection.melt(id_vars=['molecule_id','group','smiles','formula'],value_vars=['low','high'],
                                value_name='row').sort_values('row').drop_duplicates('row').set_index('row'))
        records['source']='enveda-180'
    pos=records.index.to_numpy()
    bank=defaultdict(list)
    cols=['inchikey14','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    start=0
    for batch in pq.ParquetFile(ROOT/'data_comp/train.parquet').iter_batches(batch_size=8192,columns=cols,use_threads=False):
        indices=pos[np.searchsorted(pos,start):np.searchsorted(pos,start+len(batch))]
        if len(indices):
            rows=batch.take(indices-start).to_pandas()
            meta=records.loc[indices]
            if not np.array_equal(rows.inchikey14,meta.molecule_id):
                raise ValueError('A training scan moved away from its expected structure')
            for key,row in zip(meta.group,rows.itertuples()):
                bank[key].append(measure(row.adduct,row.precursor_mz,row.ms2_mzs,row.ms2_normalized_intensities))
        start+=len(batch)
    rows=[]
    for row in records.drop_duplicates('group').itertuples():
        tags=motif_values(row.smiles)
        if tags is None:
            continue
        level=aggregate(bank[row.group])
        result=dict(group=row.group,formula=row.formula,n=len(bank[row.group]),source=row.source)
        for j,k in enumerate(MOTIFS):
            result[k]=bool(tags[j])
            result[k+'_level']=int(level[0,j])
            result[k+'_shifted']=int(level[1,j])
        rows.append(result)
    table=pd.DataFrame(rows).set_index('group')
    if len(table)==0 or set(table.formula)&held:
        raise ValueError('Calibration inventory failed its formula exclusion')
    table.to_parquet(path)
    return table


def fit():
    table=training()
    test=table.formula.map(lambda s:int.from_bytes(sha256(('ion-v1/'+s).encode()).digest()[:2],'big')%5==0)
    train,held=table.loc[~test],table.loc[test]
    weights=np.zeros((len(MOTIFS),4))
    report={}
    for j,k in enumerate(MOTIFS):
        y=train[k].to_numpy()
        level=train[k+'_level'].to_numpy()
        for threshold in (1,2,3):
            hit=level>=threshold
            npos,nneg=y.sum(),(~y).sum()
            pos,neg=(hit&y).sum(),(hit&~y).sum()
            if pos<12 or not npos or not nneg:
                continue
            lo=beta.ppf(.025,.5+pos,.5+npos-pos)
            hi=beta.ppf(.975,.5+neg,.5+nneg-neg)
            weights[j,threshold]=.6*np.clip(np.log(lo/hi),0.,3.)
        weights[j]=np.maximum.accumulate(weights[j])
        observed=held[k+'_level'].gt(0)
        shifted=held[k+'_shifted'].gt(0)
        report[k]=dict(positive=int(held[k].sum()),observed=int(observed.sum()),
                       observed_true=int((observed&held[k]).sum()),shifted=int(shifted.sum()),
                       shifted_true=int((shifted&held[k]).sum()),log_weights=weights[j].tolist())
    calibration=dict(training=len(train),held=len(held),scans=int(table.n.sum()),outcomes=report)
    (OUT/'fit.json').write_text(json.dumps(calibration,indent=2)+'\n',encoding='utf8')
    np.save(OUT/'weights.npy',weights)
    print('Calibration',len(train),'structures. Formula holdout',len(held),flush=True)
    return weights


def cross_source():
    local=training().assign(source='enveda-180')
    public=training(library=True)
    if set(local.index)&set(public.index):
        raise ValueError('Reference and competition structures overlap in calibration')
    data=pd.concat([local,public])
    held=data.formula.map(lambda s:int.from_bytes(sha256(('ion-v1/'+s).encode()).digest()[:2],'big')%5==0)
    grouping=data.source.where(data.source.isin(['enveda-180','gnps','pluskal_ms2']),'other_libraries')
    train=data.loc[~held]
    domains={k:g for k,g in train.groupby(grouping.loc[train.index])}
    weights=np.zeros((len(MOTIFS),4))
    trace={}
    for j,k in enumerate(MOTIFS):
        trace[k]={}
        for level in (1,2,3):
            supported={}
            for source,g in domains.items():
                y=g[k].to_numpy()
                hit=g[k+'_level'].ge(level).to_numpy()
                npos,nneg=y.sum(),(~y).sum()
                if npos<60 or nneg<60 or hit.sum()<16:
                    continue
                pos,neg=(y&hit).sum(),(~y&hit).sum()
                shifted=(y&g[k+'_shifted'].ge(level).to_numpy()).sum()
                lower=beta.ppf(.025,.5+pos,.5+npos-pos)
                false=beta.ppf(.975,.5+neg,.5+nneg-neg)
                offmass=beta.ppf(.975,.5+shifted,.5+npos-shifted)
                supported[source]=float(.6*np.clip(np.log(lower/max(false,offmass)),0.,3.))
            trace[k][level]=supported
            if len(supported)>=2:
                weights[j,level]=min(supported.values())
    # More measurements can support the lower-level event as well.
    weights=np.maximum.accumulate(weights,axis=1)
    report=dict(structures=len(data),fit=len(train),held=int(held.sum()),scans=int(data.n.sum()),
                training_domains={k:len(g) for k,g in domains.items()},weights=weights.tolist(),per_source=trace)
    (OUT/'cross_source_fit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    np.save(OUT/'cross_source_weights.npy',weights)
    print('Replicated marker calibration',len(train),'training structures',len(domains),'sources',flush=True)
    return weights


def grade(name,q,labels,anchors,ref,weights,replicated=False):
    measured=features(q,distinct=replicated)
    donors=donor_spectra(q)
    rows=[]
    zero=np.zeros(len(MOTIFS),dtype=int)
    for mid,answer in labels.items():
        parent=anchors[mid]
        initial=scored_rank(parent,answer)
        own,shifted=measured[mid]
        controls=measured[donors[mid]][0] if mid in donors and donors[mid] in measured else zero
        row=dict(molecule=mid,parent=initial,matched=int(np.sum(own>0)))
        for label,level in [('measured',own),('shifted',shifted),('donor',controls)]:
            if replicated:
                level=np.where(level>=2,level,0)
            variants=evidence(parent,level,weights) if ref.get(mid,0.)<.825 else (parent,parent)
            for tag,picks in zip(('full','tail'),variants):
                key=label+'_'+tag
                row[key]=initial if picks==parent else scored_rank(picks,answer)
                row[key+'_changes']=picks!=parent
        rows.append(row)
    table=pd.DataFrame(rows).set_index('molecule')
    table.to_parquet(OUT/(name+'_ranks.parquet'))
    res={k:dict(bench.paired(table.parent,table[k]),edits=int(table[k+'_changes'].sum()))
         for k in table if k not in ('parent','matched') and not k.endswith('_changes')}
    for arm in ('full','tail'):
        res[arm+'_vs_shifted']=bench.paired(table['shifted_'+arm],table['measured_'+arm])
        res[arm+'_vs_donor']=bench.paired(table['donor_'+arm],table['measured_'+arm])
    res['with_markers']=int(table.matched.gt(0).sum())
    print(name,len(table),res['with_markers'],res['measured_full']['edits'],
          round(res['measured_full']['delta'],5),round(res['measured_tail']['delta'],5),flush=True)
    return res


def run(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    replicated=mode.startswith('cross')
    weights=(cross_source() if mode=='cross' else fit() if mode=='fit' else
             np.load(OUT/('cross_source_weights.npy' if replicated else 'weights.npy')))
    prefix='cross_' if replicated else ''
    if mode.endswith('instrument'):
        folder=DATA/'tims_reference_validation'
        q=pd.read_parquet(folder/'queries.parquet')
        labels=pd.read_parquet(folder/'truth.parquet').normalized_smiles
        anchor=json.loads((folder/'anchors.json').read_bytes())
        report={'instrument':grade(prefix+'instrument',q,labels,{k:v.get('observed',[]) for k,v in anchor.items()},
                                   {},weights,replicated)}
    else:
        report={}
        for native in (True,False):
            q,_=bench.retrieval.panels(native)
            for name,truth,anchor,ref in bench.sources(native):
                report[name]=grade(prefix+name,q.loc[q.molecule_id.isin(truth.index)],truth,anchor,ref,weights,replicated)
        folder=DATA/'prospective_natural_products'
        q=pd.read_parquet(folder/'queries.parquet')
        labels=pd.read_parquet(folder/'truth.parquet').normalized_smiles
        anchors=json.loads((folder/'anchors.json').read_bytes())
        report['prospective']=grade(prefix+'prospective',q,labels,{k:r.get('observed',[]) for k,r in anchors.items()},
                                    {},weights,replicated)
        visible=features(pd.read_parquet(ROOT/'data_comp/test.parquet'))
        counts=np.stack(list(visible.values()))
        report['visible']={k:dict(observed=int((counts[:,0,j]>0).sum()),shifted=int((counts[:,1,j]>0).sum()))
                           for j,k in enumerate(MOTIFS)}
    (OUT/(mode+'_rank_report.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('fit','instrument','cross','cross_instrument'))
    RDLogger.DisableLog('rdApp.*')
    run(cli.parse_args().mode)
