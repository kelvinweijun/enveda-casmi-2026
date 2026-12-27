"""Standalone evaluation of the original Zenodo checkpoint on CPU. No competition adapter required."""
import hashlib,json,sys,math,types,os,tempfile,time
from pathlib import Path
from functools import lru_cache
from study import CACHE,ROOT
import numpy as np

base=CACHE/'MIST'
weights=base/'mist_fp.ckpt'
digest='59562ea6b41fdef0202a69b4a30dedcbc6a4ae5bb13d91ccd229c0407a832e35'
pins=json.loads((ROOT/'mist_pins.json').read_bytes())
def check():
    for name,expected in pins['files'].items():
        assert hashlib.sha256((base/'mist'/name).read_bytes()).hexdigest()==expected
    with weights.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==digest

def fetch_model():
    import requests,fetch
    for name,expected in pins['files'].items():
        endpoint='https://raw.githubusercontent.com/Janne98/mist/'+pins['source_commit']+'/src/mist/'+name
        r=requests.get(endpoint,timeout=45)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==expected
        p=base/'mist'/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(r.content)
    fetch.BASE='https://zenodo.org/records/11580401/files/'
    with weights.open('wb') as f:
        for part in fetch.stream(('mist_fp.ckpt?download=1',103416120,digest)):f.write(part)
    check()

def run():
    check()
    import torch
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    sys.path.insert(0,str(base))
    import mist.utils as utils
    from mist.utils import chem_utils,spectra_utils
    for module in [chem_utils,spectra_utils]:
        for k,v in vars(module).items():
            if not k.startswith('_'):setattr(utils,k,v)
    # The training registry and Lightning logging are unused during evaluation.
    class Module(torch.nn.Module):
        def __init__(self,**options):super().__init__()
        def save_hyperparameters(self,*args,**kwargs):pass
    train=types.ModuleType('mist.models.base')
    train.TorchModel=Module
    train.register_model=lambda c:c
    sys.modules[train.__name__]=train
    from mist.models.mist_model import MistNet
    from mist.data.data import Spectra,Mol
    from mist.data.featurizers import PeakFormulaTest,FingerprintFeaturizer
    ck=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
    hp=dict(ck['hyper_parameters'])
    net=MistNet(**hp)
    net.load_state_dict(ck['state_dict'],strict=True)
    net.eval()
    del ck
    print('MIST loaded',hp['fp_names'],flush=True)
    assert hp['fp_names']==['morgan4096']
    fp=FingerprintFeaturizer(fp_names=hp['fp_names'])
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp,torch.inference_mode():
        hp.update(subform_folder=tmp,cache_featurizers=False,augment_data=False,forward_labels=None,
                  forward_aug_folder=None,magma_folder=None)
        features=PeakFormulaTest(**hp)
        tmpfile=Path(tmp)/'query.json'
        features.spec_name_to_subform_file['query']=tmpfile
        for lab in 'AB':
            started=time.time()
            with np.load(CACHE/(lab+'.npz')) as d:
                smi,mz,it,prec,ln,nb=[d[k] for k in ['smiles','qmz','qit','qprec','qlen','donors']]
            pred=np.full((len(ln),4096),np.nan,dtype='f')
            target=np.full_like(pred,np.nan)
            j=0
            for i,n in enumerate(ln):
                if i%500==0:print(lab,i,'elapsed',int(time.time()-started),flush=True)
                a,b=mz[j:j+n],it[j:j+n]
                j+=n
                obj=Mol(Chem.MolFromSmiles(smi[i]),smiles=smi[i])
                form=obj.get_molform()
                if not utils.has_valid_els(form):continue
                size=math.prod(int(v)+1 for v in utils.formula_to_dense(form) if v>0)
                if size>250000:continue
                f=fp.featurize(obj)
                target[i]=f/np.linalg.norm(f)
                keep=(a>0)&(b>0)
                spec=utils.process_spec_file({'parentmass':prec[i]},[('query',np.stack([a[keep],b[keep]],1).astype('d'))])
                if spec is None or len(spec)==0 or len(spec)*size*8>160000000:continue
                tree=utils.get_output_dict(spec_name='query',spec=spec,form=form,mass_diff_type='ppm',
                                           mass_diff_thresh=20,ion_type='[M+H]+')
                if not tree['output_tbl'] or not tree['output_tbl']['formula']:continue
                tmpfile.write_text(json.dumps(tree))
                s=Spectra(spectra_name='query',spectra_formula=form,instrument='Orbitrap' if lab=='B' else 'timsTOF')
                item=features.featurize(s)
                p=net.encode_spectra(features.collate_fn([item]))[0].numpy()[0]
                assert np.isfinite(p).all() and np.linalg.norm(p)>0
                pred[i]=p/np.linalg.norm(p)
                if i==9:assert np.nanmax(np.nanstd(pred[:10],axis=0))>1e-4
                if '--smoke' in sys.argv and i>=13:
                    print('smoke',np.isfinite(pred[:,0]).sum(),flush=True)
                    return
            idx=(np.column_stack((np.arange(len(nb)),nb))[:,:,None]*2+np.arange(2)).reshape(-1,18)
            m=np.stack([np.einsum('ij,ij->i',target[::2]-target[1::2],pred[ix],dtype='d') for ix in idx.T],axis=1)
            np.save(CACHE/f'{lab}_mist_cpu.npy',m)
            print(lab,'valid',np.isfinite(m).all(1).sum(),flush=True)

if __name__=='__main__':
    if '--fetch' in sys.argv:fetch_model()
    else:run()
