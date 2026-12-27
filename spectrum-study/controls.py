"""Reference matching, between-library transfer and supplementary checkpoint evaluation."""
import sys,json,hashlib
from study import CACHE,OUT,ROOT,SEEDS,metrics,neural,binned,predict
import numpy as np

def simple(label):
    import torch
    from safetensors.torch import load_file
    other='B' if label=='A' else 'A'
    with np.load(CACHE/(label+'.npz')) as d:
        x=binned(d,'q')
        donors=d['donors']
        fp=d['fp']
        z=metrics(x,binned(d,'t'),donors)
        print(label,'library cosine',z['raw'].mean(),flush=True)
        np.savez_compressed(CACHE/f'{label}_cosine.npz',**z)
        q=torch.from_numpy(x)
        pooled=np.zeros(fp.shape,dtype='f')
        for seed in SEEDS:
            for j in (0,1):
                model=neural()
                model.load_state_dict(load_file(str(CACHE/f'{other}_{seed}_{j}.safetensors')))
                pooled+=predict(model.eval(),q)/6
        np.savez_compressed(CACHE/f'{label}_transfer.npz',**metrics(pooled,fp,donors))
        print(label,'transfer complete',flush=True)

def frozen(label,repo,archive):
    import torch
    from safetensors.torch import load_file
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0,str(repo.resolve()))
    from casmi.fpnet import _collate,build_model
    from casmi.config import Config
    from casmi.graphnet import make_pair_model,collate_graphs
    manifest={e['path']:e for e in json.loads((archive/'manifest.json').read_bytes())['files']}
    with np.load(CACHE/(label+'.npz')) as d:
        n=len(d['key'])
        smiles=dict(enumerate(d['smiles'].tolist()))
        rows=[]
        start=0
        mz,it,prec,ce=d['qmz'],d['qit'],d['qprec'],d['qce']
        for i,ln in enumerate(d['qlen']):
            rows.append(dict(ms2_mzs=mz[start:start+ln],ms2_normalized_intensities=it[start:start+ln],
                             precursor_mz=prec[i],adduct='[M+H]+',ionization_mode='positive',
                             instrument_type='timsTOF' if label=='A' else 'Orbitrap',collision_energy_ev=[ce[i]]))
            start+=ln
        donors=d['donors']
    settings=Config()
    settings.fpnet.d_model=128
    settings.fpnet.heads=4
    settings.fpnet.layers=3
    settings.fpnet.max_peaks=96
    settings.fpnet.nbits=2048
    checkpoints={'graphnet':'graphnet/seed-2027.safetensors',
                 'fpnet':'fpnet/matched-fpnet-validation/matched_hard_fpnet.safetensors'}
    for name,rel in checkpoints.items():
        print(label,'loading',name,flush=True)
        path=archive/rel
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[rel]['sha256']
        graph=name=='graphnet'
        model=make_pair_model(settings,hidden=128,graph_layers=3) if graph else build_model(settings)
        model.load_state_dict(load_file(str(path)),strict=True)
        model.eval()
        cand=[]
        gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        z=np.empty((n,128 if graph else 2048),dtype='f')
        with torch.inference_mode():
            for i in range(0,n,64):
                ix=list(range(i,min(i+64,n)))
                if graph:
                    kept,b=collate_graphs(ix,smiles,{},'cpu')
                    assert ix==kept
                    cand.extend(model.graph(*b).numpy())
                else:
                    cand.extend([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[k])) for k in ix])
            order=np.argsort([len(row['ms2_mzs']) for row in rows])
            for i in range(0,n,48):
                ix=order[i:i+48]
                b=_collate([rows[k] for k in ix],None,settings)
                last=max(1,int((~b['pad']).sum(1).max()))
                for k in ['mz','inten','pad']:b[k]=b[k][:,:last]
                z[ix]=(model.embed_spectrum(b) if graph else model(**b)).numpy()
                if i%1920==0:print(label,name,i,'of',n,flush=True)
        r=metrics(z,np.asarray(cand),donors)
        print(label,name,'raw',r['raw'].mean(),'adjusted',r['adjusted'].mean(),flush=True)
        np.savez_compressed(CACHE/f'{label}_{name}.npz',**r)
        del z,model,cand,r

if __name__=='__main__':
    import torch
    from pathlib import Path
    torch.set_num_threads(3)
    if '--frozen' in sys.argv:
        i=sys.argv.index('--frozen')
        for label in 'AB':frozen(label,Path(sys.argv[i+1]),Path(sys.argv[i+2]))
    else:
        for label in 'AB':simple(label)
