"""Package the published 0.524 control and a first-guess-protected spectrum reranker for official scoring."""
import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'analog_research/public_dec5/public524'
PARENT_SHA = 'bc7284fff85e56edb35d5b4d99bfe7695326e0f796d867d2829e78baf6fcee6f'
MODEL = 'mrcyrilgoud/casmi-cyril-e112-model'


def selected_source(module,names,imports):
    src = (ROOT/'casmi'/f'{module}.py').read_text(encoding='utf8')
    lines = src.splitlines(keepends=True)
    selected = {}
    for node in ast.parse(src).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            key = node.targets[0].id
        else:
            key = getattr(node,'name',None)
        if key in names:
            start = min([node.lineno,*[x.lineno for x in getattr(node,'decorator_list',[])]])-1
            selected[key] = ''.join(lines[start:node.end_lineno])
    if set(selected)!=set(names):
        raise ValueError(f'Missing implementation in {module}')
    text = imports+'\n\n'+'\n\n'.join(selected.values())
    compile(text,module,'exec')
    return text


def package():
    modules = {
        'fingerprint_agreement': (['MODEL_SHA','ADDUCT_ORDER','MORGAN','spectrum_input','condition_predictions','structure_bits'],
            'from functools import lru_cache\nimport hashlib\nfrom pathlib import Path\nimport numpy as np\n'
            'import pandas as pd\nfrom rdkit import Chem\nfrom rdkit.Chem import rdFingerprintGenerator\n'
            'from scipy.special import expit,logit\nimport torch\nfrom torch.nn import functional as nnf'),
        'pubchem_spectral_search': (['score_matrix'],'import numpy as np\nfrom scipy import sparse'),
        'isomer_disagreement': (['formula','rank_tail'],'from functools import lru_cache\nimport numpy as np\n'
            'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula\n'
            'from .fingerprint_agreement import structure_bits'),
    }
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('casmi_tail/__init__.py','')
        for mod,(names,imports) in modules.items():
            z.writestr(f'casmi_tail/{mod}.py',selected_source(mod,names,imports))
    return archive.getvalue()


def tail_cell():
    payload = package()
    return f'''import base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

_source=base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(_source).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}
_dir=Path('/tmp/casmi_frontier_tail')
with zipfile.ZipFile(io.BytesIO(_source)) as _z:
    _z.extractall(_dir)
sys.path.insert(0,str(_dir))
from casmi_tail.fingerprint_agreement import condition_predictions
from casmi_tail.isomer_disagreement import rank_tail

RDLogger.DisableLog('rdApp.*')
_mounted=Path('/kaggle/input')
_model=next(p for p in _mounted.rglob('model.pt') if 'casmi-cyril-e112-model' in p.parts)
_work=Path(ROOT)
_target=_work/'submission.csv'
_frame=pd.read_csv(_target,dtype=str,keep_default_na=False)
assert list(_frame)==['molecule_id','smiles'] and _frame.molecule_id.is_unique
_query=pd.read_parquet(Path(COMP)/'test.parquet')
_query['molecule_id']=_query.molecule_id.astype(str)
assert set(_frame.molecule_id)==set(_query.molecule_id)
_original=_frame.set_index('molecule_id').smiles.map(lambda s:[x.strip() for x in s.split(';') if x.strip()]).to_dict()
# The public commit may write the organizer's format template. Official output
# always receives the reranker after the source pipeline finishes.
_scoring=bool(globals().get('IS_RERUN'))
if _scoring and (not all(_original.values()) or not globals().get('PIPELINE_DONE',True)):
    raise ValueError('The parent did not complete its competition predictions')
torch.set_num_threads(2)
_scores=condition_predictions(_query,_model,device='cpu')
_result=rank_tail(_original,_scores)
assert all(a[:1]==_result[m][:1] and sorted(a)==sorted(_result[m]) and len(a)<=25 for m,a in _original.items())
_counts=dict(queries=len(_original),with_spectra=len(_scores),lists_changed=sum(_original[m]!=x for m,x in _result.items()),
             first_guesses_changed=0,official_rerun=_scoring)
if _scoring or all(_original.values()):
    _frame['smiles']=_frame.molecule_id.map(lambda m:';'.join(_result[m]))
    _tmp=_target.with_suffix('.tail_tmp')
    _frame.to_csv(_tmp,index=False)
    _tmp.replace(_target)
(_work/'isomer_tail_audit.json').write_text(json.dumps(_counts,indent=2))
print(_counts,flush=True)
'''


def write_pair():
    parent_path=PARENT/'notebook.ipynb'
    if hashlib.sha256(parent_path.read_bytes()).hexdigest()!=PARENT_SHA:
        raise ValueError('Public 0.524 version differs from the verified source')
    meta=json.loads((PARENT/'public-metadata.json').read_bytes())
    if meta['currentVersionNumber']!=2:
        raise ValueError('Unexpected parent version')
    code=tail_cell()
    compile(code,'isomer_tail','exec')
    for tail,slug,title in [
        (False,'casmi26-frontier-control-524','CASMI26 Frontier Control 524'),
        (True,'casmi26-frontier-fingerprint-tail','CASMI26 Frontier Fingerprint Tail')]:
        nb=json.loads(parent_path.read_bytes())
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                cell.update(outputs=[],execution_count=None)
        credit=('The public baseline is [Omer Faruk Merey’s 0.524 notebook, version 2]'
                '(https://www.kaggle.com/code/omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps). '
                'Its original attribution and executable cells are included.')
        if tail:
            credit += (' Our final step compares same-formula structures at ranks 2–12 using '
                       '[Cyril Goud’s CC0 spectrum-to-fingerprint checkpoint]'
                       '(https://www.kaggle.com/datasets/mrcyrilgoud/casmi-cyril-e112-model). '
                       'It keeps each molecular formula in its original slots and retains the first guess.')
        nb['cells'].append(dict(cell_type='markdown',id='attribution',metadata={},source=[credit+'\n']))
        if tail:
            nb['cells'].append(dict(cell_type='code',id='independent-tail',metadata={},outputs=[],execution_count=None,
                                    source=code.splitlines(keepends=True)))
        out=ROOT/('kaggle_frontier_tail' if tail else 'kaggle_frontier_control')
        out.mkdir(exist_ok=True)
        data=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
        if len(data)>=1048576:
            raise ValueError('Scoring notebook exceeds Kaggle source-size limit')
        (out/'notebook.ipynb').write_bytes(data)
        config=dict(id='varianceofx/'+slug,title=title,code_file='notebook.ipynb',is_private=True,
            language='python',kernel_type='notebook',enable_gpu=True,enable_internet=False,
            dataset_sources=meta['datasetDataSources']+([MODEL] if tail else []),kernel_sources=meta['kernelDataSources'],
            competition_sources=meta['competitionDataSources'],docker_image=meta['dockerImage'],machine_shape=meta['machineShape'])
        (out/'kernel-metadata.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf8')
        print(slug,len(data),'bytes',flush=True)


if __name__=='__main__':
    write_pair()
