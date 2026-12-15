"""Package query-conditioned natural-product generation on the team's existing Kaggle validation panels."""
import base64
import hashlib
import io
import json
import zipfile
from importlib import import_module
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODULES=import_module('90_build_catalogue_submission').MODULES + ['fragment_differences','virtual_products']
PANELS={'archive':'casmi26-509-archive-validation','development':'casmi26-509-analogue-validation',
        'independent':'casmi26-509-independent-validation'}


def main():
    dest=ROOT/'kaggle_virtual_product_validation'
    dest.mkdir(exist_ok=True)
    package=io.BytesIO()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('casmi/__init__.py','')
        for name in MODULES:
            z.write(ROOT/f'casmi/{name}.py',f'casmi/{name}.py')
        z.write(ROOT/'analog_research/fragment_difference_fit/with_differences.npz','with_differences.npz')
        z.write(ROOT/'analog_research/catalogue_engine_replay/documentation.npz','documentation.npz')
    blob=package.getvalue()
    code=f'''import base64, hashlib, importlib.metadata, io, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd
import torch
inp,out=Path('/kaggle/input'),Path('/kaggle/working')
try:
    version=importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError:
    version=''
if version.replace('.03.','.3.')!='2026.3.3':
    abi=f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
    wheel=next(inp.rglob(f'rdkit-2026.3.3-{{abi}}-*.whl'))
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import RDLogger,rdBase
assert rdBase.rdkitVersion=='2026.03.3'
RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(2)
data=base64.b64decode({base64.b64encode(blob).decode()!r})
assert hashlib.sha256(data).hexdigest()=={hashlib.sha256(blob).hexdigest()!r}
work=Path('/tmp/virtual_product_search')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(work)
sys.path.insert(0,str(work))
from casmi.catalogue_evidence import natural_catalog
from casmi.virtual_products import virtual_candidates,order_products
natural=natural_catalog(next(inp.rglob('coconut_csv_lite-09-2026.csv')),work/'documentation.npz')
weights=work/'with_differences.npz'
paths=list(inp.rglob('effective_query_spectra.parquet'))
device='cuda' if torch.cuda.is_available() else 'cpu'
for name, slug in {PANELS!r}.items():
    inputs=[p for p in paths if slug in p.parts]
    if len(inputs)!=1:
        raise ValueError(f'Expected one panel for {{name}}, found {{inputs}} among {{paths}}')
    query=pd.read_parquet(inputs[0])
    print(name,query.molecule_id.nunique(),'queries',device,flush=True)
    generated=virtual_candidates(query,natural,weights,control=True,device=device)
    ordered=order_products(query,generated,weights,device=device)
    ordered.to_parquet(out/(name+'_products.parquet'),index=False)
    print(name,len(ordered),'scored products',flush=True)
'''
    compile(code,'virtual-validation','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
            cells=[dict(cell_type='code',id='score-virtual-products',metadata={},outputs=[],execution_count=None,source=code.splitlines(True))])
    target=dest/'notebook.ipynb'
    target.write_text(json.dumps(nb,separators=(',',':')),encoding='utf8')
    if target.stat().st_size>1000000:
        raise ValueError('Notebook exceeds source-size limit')
    meta=dict(id='training-owner-b/casmi26-virtual-product-validation',title='CASMI26 Virtual Product Validation',
              code_file=target.name,language='python',kernel_type='notebook',is_private=True,
              enable_gpu=True,enable_internet=False,dataset_sources=['metric/rdkit-2026-3-3-wheel',
              'pri2si17/coconut-natural-products-2026-09'],kernel_sources=['training-owner-b/'+s for s in PANELS.values()],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('Packaged',target.stat().st_size,'bytes for three labelled-data validation panels',flush=True)


if __name__=='__main__':
    main()
