"""Optional CPU route for the public ICEBERG package. Records the installed RDKit version."""
import os,sys,hashlib,json,time,types
from pathlib import Path
from study import CACHE,ROOT
import numpy as np

pkg=CACHE/'ice'
def log(*s):print(*s,flush=True)
def verify(fetch=False):
    if fetch:
        import requests,io,zipfile
        r=requests.get('https://www.kaggle.com/api/v1/datasets/download/ahmedberatozer/casmi26-iceberg',timeout=100)
        r.raise_for_status()
        z=zipfile.ZipFile(io.BytesIO(r.content))
    for name,h in json.loads((ROOT/'ice_pins.json').read_bytes()).items():
        dest=pkg/name
        if fetch:
            assert dest.resolve().is_relative_to(pkg.resolve())
            buf=z.read(name)
            assert hashlib.sha256(buf).hexdigest()==h
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(buf)
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==h

def main():
    verify()
    import torch
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True,warn_only=True)
    sys.path.insert(0,str(pkg))
    import ice_runner as ice
    # Only the trainer's parameter-free base class and logging decorators are replaced.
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
    args=ice.parse([str(pkg),'unused','unused','--site','none','--any-rdkit','--device','cpu'])
    ver=ice.setup_env(args,log)
    log('ICEBERG CPU',ver)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    model=ice.load_model(str(pkg),'cpu',log)
    for label in 'BA':
        inst='QTOF' if label=='A' else 'Orbitrap'
        with np.load(CACHE/f'{label}.npz') as d:
            mz,it,prec,ln,smiles,nb,ce=[d[k] for k in ['qmz','qit','qprec','qlen','smiles','donors','qce']]
        sel=(np.column_stack([np.arange(len(nb)),nb])[:,:,None]*2+np.arange(2)).reshape(-1,18)
        offsets=np.r_[0,np.cumsum(ln)]
        queries=[]
        def peaks(i):
            if queries[i] is None:
                s=slice(offsets[i],offsets[i+1])
                queries[i]=ice.prep_spectrum(dict(mz=mz[s],it=it[s],prec=prec[i]))
            return queries[i]
        queries=[None]*len(ln)
        jobs=[(str(s),'[M+H]+',inst,ice.ce_bucket(c)) for s,c in zip(smiles,ce)]
        path=CACHE/f'{label}_ice_cpu.npy'
        margins=np.load(path) if path.exists() else np.full(sel.shape,np.nan)
        start=time.time()
        todo=[i for i in range(len(nb)) if not np.isfinite(margins[i]).all()]
        if '--limit' in sys.argv:
            limit=int(sys.argv[sys.argv.index('--limit')+1])
            todo=[i for i in todo if i<limit]
        assert all(jobs[i][3]==jobs[i+1][3] for i in range(0,len(jobs),2))
        for j in range(0,len(todo),64):
            ids=todo[j:j+64]
            pred=ice.Predictor(model,'cpu',24,log)
            batch={jobs[2*i+k] for i in ids for k in (0,1) if ice.smiles_ok(jobs[2*i+k][0])[0]}
            pred.predict(batch,float('inf'))
            for i in ids:
                sides=[]
                for job in jobs[2*i:2*i+2]:
                    r=pred.cache.get(job)
                    if r is None:break
                    pm,pp=ice.prep_query(*r,ice.FLOOR,ice.TOPK,ice.POWER,ice.ENTW)
                    sides.append(np.array([ice.entropy_sim(*peaks(k),pm,pp,ice.TOL,ice.PPM) for k in sel[i]]))
                if len(sides)==2:margins[i]=sides[0]-sides[1]
            if j==0 and not np.isfinite(margins).any():raise ValueError('No predictions')
            np.save(path,margins)
            log(label,j+len(ids),'pairs',int(time.time()-start),'seconds',int(np.isfinite(margins).all(1).sum()))
            if '--smoke' in sys.argv:return
if __name__=='__main__':
    if '--fetch' in sys.argv:verify(True)
    else:main()
