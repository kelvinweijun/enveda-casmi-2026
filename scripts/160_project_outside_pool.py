"""Replay the three submitted FPNet components, keeping separate views for disagreement tests."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research'
OUT=DATA/'outside_pool'
sys.path.insert(0,str(ROOT))


def verify():
    manifest=json.loads((ROOT/'tools/_assets_meta/MANIFEST.json').read_bytes())['files']
    for rel in ['v2_pool/fp_bits.npy','v2_pool/pool_meta.parquet','v3_models/fpnet_0.pt',
                'v3_models/fpnet_1.pt','v3_models/code/casmi/chem.py','v3_models/code/casmi/fpnet.py',
                'v3_models/code/casmi/spectra.py','fold/fpnet_fold0.pt']:
        expected=('ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0'
                  if rel.startswith('fold/') else manifest[rel]['sha256'])
        if sha256((OUT/rel.split('/',1)[1]).read_bytes()).hexdigest()!=expected:
            raise ValueError('Model asset checksum mismatch: '+rel)


def query_sets():
    for label,folder in [('GNPS','external_structure_benchmark'),('MassBank','massbank_external_panel')]:
        yield label,pd.read_parquet(DATA/folder/'queries.parquet')


def inputs(frame):
    from analog_research.outside_pool.code.casmi import chem,fpnet,spectra
    views=[]
    for row in frame.iloc[:16].itertuples():
        ev=np.asarray(row.collision_energy_ev,dtype=float).reshape(-1)
        views.append((row.adduct,row.precursor_mz,1 if row.ionization_mode=='positive' else -1,
                      float(ev.mean()) if len(ev) else np.nan,max(1,len(ev)),row.ms2_mzs,row.ms2_normalized_intensities))
    count=len(views)
    for polarity in (1,-1):
        group=[v for v in views[:count] if v[2]==polarity]
        if not group:
            continue
        adducts=[v[0] for v in group]
        energies=[v[3] for v in group if np.isfinite(v[3])]
        merged=spectra.merge_spectra([(np.asarray(v[5],float),np.asarray(v[6],float)) for v in group])
        views.append((max(adducts,key=adducts.count),np.median([v[1] for v in group]),polarity,
                      np.mean(energies) if energies else np.nan,sum(v[4] for v in group),*merged))
    items=[]
    for adduct,precursor,mode,energy,n,mz,intensity in views:
        pm,pi=fpnet.prep_peaks(mz,intensity,precursor)
        items.append(dict(mz=pm,it=pi,prec=precursor,adduct_ix=chem.adduct_index(adduct),
                          ce=energy if np.isfinite(energy) else 0.,ce_known=float(np.isfinite(energy)),
                          n_merged=min(8,n),mode=mode))
    return items,count


def project(queries,dest):
    import torch
    from analog_research.outside_pool.code.casmi import fpnet
    records=[]
    items=[]
    for mid,frame in queries.groupby('molecule_id',sort=True):
        block,count=inputs(frame)
        records.append((mid,len(items),count,len(block)))
        items.extend(block)
    order=np.argsort([len(x['mz']) for x in items],kind='stable')
    logits=[]
    for stem in ('fpnet_0','fpnet_1','fpnet_fold0'):
        ck=torch.load(OUT/(stem+'.pt'),map_location='cpu',weights_only=True,mmap=True)
        model=fpnet.FPNet(ck['nbits'],d=ck['d'],layers=ck['layers'],heads=ck['heads'])
        model.load_state_dict(ck['model'])
        model.eval()
        predictions=np.empty((len(items),ck['nbits']),dtype=np.float32)
        with torch.inference_mode():
            for start in range(0,len(order),16):
                batch=order[start:start+16]
                args=fpnet.collate([items[j] for j in batch],'cpu')
                predictions[batch]=model(*args)[0].numpy()
        logits.append(predictions)
        print(stem,'projected',len(items),'individual and merged views',flush=True)
        del model,ck
    values=np.stack(logits)
    if not np.isfinite(values).all():
        raise ValueError('Invalid spectrum predictions')
    dest.mkdir(exist_ok=True)
    for mid,start,n,total in records:
        block=values[:,start:start+total]
        z=1.5*.5*(block[:,:n].mean(0).mean(0)+block[:,n:].mean(0).mean(0))
        np.savez_compressed(dest/(mid+'.npz'),views=block,n=n,z=z)


def main():
    verify()
    import torch
    torch.set_num_threads(4)
    native=pd.read_parquet(ROOT/'data_comp/train.parquet',filters=[('ingest_lib','=','enveda-np-examples')])
    with np.load(ROOT/'tools/_panel/panel_logits.npz') as reference:
        control=list(reference['keys'][np.isin(reference['keys'],native.inchikey14)][:8])
        native=native.loc[native.inchikey14.isin(control)].rename(columns={'inchikey14':'molecule_id'})
        q=pd.concat([native,*[frame for _,frame in query_sets()]],ignore_index=True)
        dest=OUT/'logits'
        project(q,dest)
        stats={}
        for key in control:
            with np.load(dest/(key+'.npz')) as saved:
                z=saved['z']
            idx=list(reference['keys']).index(key)
            target=reference['ab'][idx]+.5*reference['fold0'][idx]
            stats[key]=dict(cosine=float(z@target/(np.linalg.norm(z)*np.linalg.norm(target))),
                            ratio=float(np.linalg.norm(z)/np.linalg.norm(target)))
        (OUT/'alignment.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
        print('Control cosines', [round(v['cosine'],6) for v in stats.values()],flush=True)
        if min(v['cosine'] for v in stats.values())<.995:
            raise ValueError('Public model predictions differ from the reference panel')


if __name__=='__main__':
    main()
