"""Keep the raw retrieval and gate units, then equalize model scales in the full-fingerprint sort."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import ast
import inspect
import json
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

pack=import_module('132_build_pubchem_mass_entry')
model=import_module('168_validate_balanced_search')
DEST=pack.ROOT/'kaggle_balanced_search_531'
SLUG='varianceofx/casmi26-balanced-search-531'


def patch(source):
    runner=pack.value(source,'RUNNER')
    worker=pack.value(source,'V17_PATCH')
    replace=pack.replace_once
    runner=replace(runner,'bank = fpnet.ModelBank(models + [fold0], device=dev)',
                   'banks = [fpnet.ModelBank([path], device=dev) for path in models + [fold0]]\n    bank = banks[0]')
    runner=replace(runner,'z = pc.molecule_logits(bank, spectra)',
                   'components = np.stack([pc.molecule_logits(b, spectra) for b in banks])\n'
                   '            z = components.mean(axis=0)')
    runner=replace(runner,'tasks.append((mid, target, z))','tasks.append((mid, target, z, components))')
    runner=replace(runner,'del bank; torch.cuda.empty_cache()','del banks, bank; torch.cuda.empty_cache()')
    runner=replace(runner,' **extra[mid])'," model_scale=d.get('model_scale'), **extra[mid])")
    worker=replace(worker,'mid, target, z = task','mid, target, z, components = task')
    worker=replace(worker,'fz, idx = [], []','fz, idx, by_model = [], [], []')
    worker=replace(worker,'fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))',
                   'vector = fp[bits].astype(np.float32)\n'
                   '        fz.append(float(vector @ z)); idx.append(int(i))\n'
                   '        by_model.append(components @ vector)')
    worker=replace(worker,'zf = (fz - fz.mean()) / (fz.std() + 1e-9)',
                   'zf = balanced_scores(by_model)\n'
                   "    diag['model_scale'] = np.asarray(by_model, dtype=float).std(axis=0).tolist()")
    worker+='\n'+inspect.getsource(model.balanced_scores)
    for text in (runner,worker):
        compile(text,'balanced_search','exec')
    return pack.set_value(pack.set_value(source,'RUNNER',runner),'V17_PATCH',worker)


def verify(prior,rebuilt):
    worker=pack.value(''.join(rebuilt['cells'][34]['source']),'V17_PATCH')
    # Synthetic basis fingerprints make raw projection and model choice independently checkable.
    names=['CCO','CCN','CO','CC']
    buf=b''.join(s.encode('ascii') for s in names)
    store=dict(name='tier',mass=np.full(4,100.),off=np.cumsum([0,*map(len,names)]),
               buf=np.frombuffer(buf,np.uint8),ls=np.zeros(4))
    chem=SimpleNamespace(raw_fingerprint=lambda s:np.eye(4)[names.index(s)],score_key=lambda s:s)
    ns=dict(np=np,time=time,PC_N1=5000,K=25,PPM=10.,_POP_LAM=.15,_POP_UNION=200,
            _W=dict(chem=chem,Chem=Chem,ecfp4=rdFingerprintGenerator.GetMorganGenerator(fpSize=128),
                    raw_e=[0,1,2,3],sel_e=[0,1,2,3],bits=np.arange(4),pool_keys={'CO'},ls=True,pc_stores=[store]))
    nodes=[node for node in ast.parse(worker).body if isinstance(node,ast.FunctionDef)
           and node.name in ('probe_one','_window_bundle','balanced_scores')]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'worker','exec'),ns)
    values=np.array([[101.,75.,90.,0.],[1.,2.,1.,0.],[1.,2.,1.,0.]],np.float32)
    for factor in (1.,5.):
        x=values.copy()
        x[0]*=factor
        z=x.mean(0)
        _,order,scores,keys,diag=ns['probe_one'](('id',100.,z,x))
        expected=model.balanced_scores(x.T)
        if (order!=['CCN','CCO','CC'] or order!=keys or diag['fz_top']!=z[0]
                or diag['promotion_evidence']['CCN']['raw_fz']!=z[1]
                or not np.allclose(scores,expected[[1,0,3]])):
            raise ValueError('Unexpected result in the model-scaling fixture')


def main():
    pack.build_entry({34:patch},verify,DEST,SLUG,'CASMI26 Balanced Search 531')
    path=DEST/'notebook.ipynb'
    nb=json.loads(path.read_bytes())
    source="""import json
from pathlib import Path
import numpy as np
_root=Path(ROOT)
_records=json.loads((_root/'pc_lists.json').read_bytes())
_scales=[r['model_scale'] for r in _records.values() if r.get('model_scale') is not None]
if not _scales or np.shape(_scales)!=(len(_scales),3) or not np.isfinite(_scales).all():
    raise ValueError('Missing or malformed per-model scores')
_audit=dict(queries=len(_records),scored=len(_scales),median_spread=np.median(_scales,axis=0).tolist())
(_root/'balanced_search_audit.json').write_text(json.dumps(_audit,indent=2),encoding='utf8')
print('Balanced search',_audit)
"""
    compile(source,'audit','exec')
    nb['cells'].append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=source.splitlines(keepends=True)))
    blob=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(blob)>=1048576:
        raise ValueError('Oversized notebook')
    pack.unpack(json.loads(blob))
    path.write_bytes(blob)
    model.DEST.mkdir(exist_ok=True)
    audit=dict(entry_sha256=pack.digest(blob),parent_sha256=pack.PARENT_SHA,fixture=True)
    (model.DEST/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
