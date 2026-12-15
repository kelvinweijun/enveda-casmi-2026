"""Local CPU replay of the 12 public rankers on saved external candidate lists.

Use weights-only loading, pin the fusion cell and keep per-candidate scores
for rank experiments. No hidden inputs or test labels are read.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research'
SOURCE=DATA/'silver_dec13'
OUT=SOURCE/'iter17_cpu'
FOLDERS={'GNPS':'external_structure_benchmark','MassBank':'massbank_external_panel','confirmation':'outside_pool/confirmation',
         'prospective_natural_products':'prospective_natural_products','tims_reference_validation':'tims_reference_validation'}


def inputs(names,limit):
    frames=[]
    jn={n:{} for n in ('v10','v9','cp','v11')}
    rows=[]
    for name in names:
        q=pd.read_parquet(DATA/FOLDERS[name]/'queries.parquet')
        frames.append(q)
        sub='full' if name in ('GNPS','MassBank','confirmation') else 'predictions'
        count=0
        for mid in sorted(q.molecule_id.unique()):
            path=DATA/'neural_replay'/sub/(mid+'.json')
            if not path.exists():
                continue
            rec=json.loads(path.read_bytes())
            seq=rec['smiles']
            if len(seq)<3:
                continue
            assert rec['source']==name and len(set(seq))==len(seq)
            for n in jn:
                jn[n][mid]=dict(zip(seq,rec['scores'][n]))
            rows.append((mid,';'.join(seq)))
            count+=1
            if limit and count>=limit:
                break
    sub=pd.DataFrame(rows,columns=['molecule_id','smiles'])
    q=pd.concat(frames,ignore_index=True)
    assert sub.molecule_id.is_unique
    return sub,q[q.molecule_id.isin(sub.molecule_id)],jn


def run(names,limit=0,*,prepared=None):
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
    import torch
    torch.set_num_threads(4)
    dest=OUT/('_'.join(names)+('_smoke' if limit else ''))
    dest.mkdir(exist_ok=True,parents=True)
    code=next((SOURCE/'model_code').rglob('fpnet6.py')).parent
    (code/'__init__.py').touch()
    shutil.copyfile(DATA/'outside_pool/code/casmi/chem.py',code/'chem.py')
    sub,q,jn=inputs(names,limit) if prepared is None else prepared
    print('Replay',len(sub),'molecules',len(q),'spectra',flush=True)
    sub.to_csv(dest/'submission.csv',index=False)
    q=q.copy()
    for field in ('ms2_mzs','ms2_normalized_intensities','collision_energy_ev'):
        q[field]=q[field].map(lambda x:np.asarray(x,dtype=float).reshape(-1).tolist() if x is not None else [])
    q[['molecule_id','ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct','ionization_mode',
       'collision_energy_ev']].to_parquet(dest/'query.parquet',index=False)
    nb=json.loads(next((SOURCE/'rank3').glob('*.ipynb')).read_bytes())
    cell=''.join(nb['cells'][41]['source'])
    assert hashlib.sha256(cell.encode()).hexdigest()=='205b3a94ddf7088b3a5b726b8ae65658cf7ba6eeb9b43c770ef748f51cb4a2ae'
    cell=cell.split('def _run_neon17_cell39(')[0].replace('weights_only=False','weights_only=True')
    hook='        reordered = [top25[i] for i in order]'
    assert cell.count(hook)==1
    cell=cell.replace(hook,'''        _save[mid]=dict(names=model_names+[x for x,_ in jn4_weights],scores=mat.tolist(),
                        smiles=top25,order=order.tolist(),signal=sig.tolist(),jn4=jn4_z.tolist() if len(jn_cols)==4 else [],
                        self_score=sig_self.tolist(),rrf=z_rrf.tolist())
'''+hook)
    outputs={}
    ns={'__name__':'iter17_replay','_save':outputs}
    exec(compile(cell,'pinned_fusion','exec'),ns)
    report=ns['run_neon17_e160_12arch_fdb_fusion'](dest,dest/'submission.csv',jn,dest/'query.parquet',
            assets_root=SOURCE/'neon',models_dir_override=SOURCE/'neon',device='cpu',lib_shield_override={},
            casmi_code_override=code.parent,fp_bits_override=DATA/'outside_pool/fp_bits.npy',v2_pool_override=dest)
    assert report.get('all_eight_self_ok') and len(outputs)==len(sub) and report['r1_moved']==0,report
    actual=pd.read_csv(dest/'submission.csv',dtype=str).set_index('molecule_id')
    for mid,r in outputs.items():
        sig=np.asarray(r['signal'])
        score=-np.log1p(np.arange(len(sig)))+.31*sig
        expected=[0,*list(1+np.argsort(-score[1:],kind='stable'))]
        assert expected==r['order'] and [r['smiles'][i] for i in expected]==actual.at[mid,'smiles'].split(';')
    (dest/'outputs.json').write_text(json.dumps(outputs))
    print('Verified',len(outputs),'rankings',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('names',nargs='+',choices=FOLDERS)
    cli.add_argument('--limit',type=int,default=0)
    args=cli.parse_args()
    run(args.names,args.limit)
