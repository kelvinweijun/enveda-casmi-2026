"""Offline evaluation using public packages mounted on Kaggle."""
import os,sys,time,base64,hashlib,json,zlib,traceback
from pathlib import Path
from collections import Counter
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import pyarrow.parquet as pq

PAYLOAD = None
INPUT=Path('/kaggle/input')
START=time.time()
def log(*args):
    print(int(time.time()-START),*args,flush=True)

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def records():
    def unpack(x):return np.frombuffer(zlib.decompress(base64.b64decode(x)),dtype='<i4')
    t=next(f for f in INPUT.rglob('train.parquet') if f.stat().st_size==3033286496)
    pf=pq.ParquetFile(t)
    ids={k:unpack(v[0]) for k,v in PAYLOAD.items()}
    selected=np.sort(np.concatenate(list(ids.values())))
    offset=0
    rows={}
    cols=['inchikey14','normalized_smiles','molecular_formula','precursor_mz','ms2_mzs',
          'ms2_normalized_intensities','collision_energy_ev','instrument_type','adduct']
    for b in pf.iter_batches(batch_size=8192,columns=cols):
        loc=selected[(selected>=offset)&(selected<offset+len(b))]
        if len(loc):
            sub=b.take(loc-offset)
            for j,i in enumerate(loc):
                rows[i]={k:sub[k][j].as_py() if p not in [4,5] else sub[k][j].values.to_numpy().copy()
                         for p,k in enumerate(cols)}
        offset+=len(b)
    panels={}
    for label,ix in ids.items():
        r=[rows[i] for i in ix]
        assert hashlib.sha256(''.join(x['inchikey14'] for x in r).encode()).hexdigest()==PAYLOAD[label][2]
        donors=unpack(PAYLOAD[label][1]).reshape(-1,8)
        index=(np.column_stack((np.arange(len(donors)),donors))[:,:,None]*2+np.arange(2)).reshape(-1,18)
        panels[label]=(r,index)
    return panels

def mist(panels):
    f=next(INPUT.rglob('mist_adapter.py'))
    assert sha(f)=='36e70ea41e38179136cbe49fa5b2a62b59fe466178cd245589ab0e446934b4bd'
    sys.path.insert(0,str(f.parent))
    from mist_adapter import MistAdapter
    model=MistAdapter(f.parent.parent,'/tmp/mist_trees',device='cuda')
    log('MIST loaded')
    for label,(rows,index) in panels.items():
        pred=np.full((len(rows),4096),np.nan,dtype='f')
        fps=np.full_like(pred,np.nan)
        dropped=Counter()
        for i,row in enumerate(rows):
            try:
                formula,fp,num=model.candidate(row['normalized_smiles'])
                fps[i]=fp/np.linalg.norm(fp)
                feature,_=model.feature(row,formula,label+str(i),num)
                p=model.predict([feature])[0]
                pred[i]=p/np.linalg.norm(p)
            except ValueError as exc:
                dropped[str(exc)[:65]]+=1
            if (i+1)%500==0:log(label,'mist',i+1,'skips',sum(dropped.values()))
            if i==60 and not np.isfinite(pred[:61]).any():raise RuntimeError(str(dropped.most_common(3)))
        margins=np.stack([np.einsum('ij,ij->i',fps[::2]-fps[1::2],pred[ix],dtype='d') for ix in index.T],axis=1)
        np.save(label+'_mist.npy',margins)
        log(label,'MIST ready',np.isfinite(margins).all(1).sum(),dropped.most_common(8))

def ice(panels,ir,pkg):
    import torch
    torch.use_deterministic_algorithms(True,warn_only=True)
    cfg=ir.parse([str(pkg),'unused','unused','--site','none','--any-rdkit'])
    version=ir.setup_env(cfg,log)
    log('ICEBERG rdkit',version)
    model=ir.load_model(str(pkg),'cuda',log)
    for label,(rows,index) in panels.items():
        predictor=ir.Predictor(model,'cuda',64,log)
        ins='QTOF' if label=='A' else 'Orbitrap'
        queries=[ir.prep_spectrum(dict(mz=row['ms2_mzs'],it=row['ms2_normalized_intensities'],
                                       prec=row['precursor_mz'])) for row in rows]
        jobs=[(r['normalized_smiles'],'[M+H]+',ins,ir.ce_bucket(np.mean(r['collision_energy_ev']))) for r in rows]
        assert all(jobs[i][3]==jobs[i+1][3] for i in range(0,len(rows),2))
        for j in range(0,len(jobs),1024):
            batch={v for v in jobs[j:j+1024] if ir.smiles_ok(v[0])[0]}
            predictor.predict(batch,float('inf'))
            log(label,'ice',j,predictor.n_pred,predictor.n_fail)
            if not predictor.n_pred:raise RuntimeError('No valid ICEBERG output')
        margins=np.full(index.shape,np.nan)
        for i,ix in enumerate(index):
            sims=[]
            for job in jobs[2*i:2*i+2]:
                pred=predictor.cache.get(job)
                if pred is None or not len(pred[0]):break
                pm,pp=ir.prep_query(*pred,ir.FLOOR,ir.TOPK,ir.POWER,ir.ENTW)
                sims.append(np.array([ir.entropy_sim(*queries[j],pm,pp,ir.TOL,ir.PPM) for j in ix]))
            if len(sims)==2:margins[i]=sims[0]-sims[1]
        np.save(label+'_ice.npy',margins)
        log(label,'ICEBERG ready',np.isfinite(margins).all(1).sum())

def main():
    f=next(INPUT.rglob('ice_runner.py'))
    pkg=f.parent
    assert sha(f)=='dc0d5d1e14053e2e7d9088817c620d6615372abc3afdd02be2fc7ff9ee0b2802'
    manifest=json.loads((pkg/'MANIFEST.json').read_bytes())
    for fn,expected in manifest['files'].items():
        if fn=='dataset-metadata.json':continue
        assert sha(pkg/fn)==expected['sha256'],fn
    sys.path.insert(0,str(pkg))
    import ice_runner as ir
    import subprocess,types
    if sys.version_info[:2]==(3,13):
        req=Path('/tmp/rdkit-requirements.txt')
        req.write_text('rdkit==2025.3.6 --hash=sha256:8bb52f5fc9f1a93817264dffc0ac8b20cea71091f9b8a253ebd288aeae26032f\n')
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--require-hashes',
                        '--target','/tmp/ice_site','-r',str(req)],timeout=180,check=False)
    elif sys.version_info[:2]==(3,12):
        ir.install_site(str(pkg),'/tmp/ice_site',log)
    sys.path.insert(0,'/tmp/ice_site')
    import torch
    class Module(torch.nn.Module):
        def save_hyperparameters(self):pass
        def freeze(self):
            self.requires_grad_(False)
            self.eval()
        @property
        def device(self):return next(self.parameters()).device
    for key in ['pytorch_lightning','pytorch_lightning.loggers','pytorch_lightning.loggers.logger',
                'pytorch_lightning.utilities']:
        sys.modules[key]=types.ModuleType(key)
    sys.modules['pytorch_lightning'].LightningModule=Module
    sys.modules['pytorch_lightning.loggers.logger'].Logger=object
    sys.modules['pytorch_lightning.loggers.logger'].rank_zero_experiment=lambda f:f
    sys.modules['pytorch_lightning.utilities'].rank_zero_only=lambda f:f
    torch.set_num_threads(2)
    log('device',torch.cuda.get_device_name(),torch.__version__)
    panels=records()
    log('selection verified')
    for fn in [lambda:ice(panels,ir,pkg)]:
        try:fn()
        except Exception:traceback.print_exc()
        torch.cuda.empty_cache()
    log('files',sorted(p.name for p in Path('.').glob('*.npy')))

if __name__=='__main__':main()
