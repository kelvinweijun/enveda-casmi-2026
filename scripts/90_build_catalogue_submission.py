"""Build the team's standalone open-catalogue scorer from documented structures and measured spectra."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULES = ['analogue_neighborhood','chemistry','compact_spectral','energy_references','energy_spectrum',
           'forward_spectrum','isomer_matcher','reference_consensus','scoring_identity','similarity',
           'spectral_edits','spectrum','catalogue_evidence']


def coconut_counts(december):
    chunks = []
    with zipfile.ZipFile(december) as archive:
        filename, = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        with archive.open(filename) as source:
            cols = ['standard_inchi_key','dois','organisms','collections']
            for part in pd.read_csv(source, usecols=cols, chunksize=25000):
                evidence = np.zeros(len(part))
                for field, weight in [('dois',.33),('organisms',.22),('collections',.18)]:
                    val = part[field].fillna('')
                    count = (val.str.count(r'\|') + val.ne('').astype(int)).clip(upper=100)
                    evidence += weight * np.log1p(count.to_numpy(dtype=float))
                chunks.append(pd.Series(evidence, index=part.standard_inchi_key.str[:14].to_numpy()))
    return pd.concat(chunks).groupby(level=0).max()


def documentation(december, september):
    """Align public bibliographic counts to the mounted structures before packing a small byte vector."""
    keys = pd.read_csv(september, usecols=['standard_inchi_key']).standard_inchi_key.str[:14].fillna('')
    best = coconut_counts(december)
    scores = keys.map(best).fillna(0.)
    if scores.max() <= 0 or scores.nunique() < 2:
        raise ValueError('No usable variation in the public documentation counts')
    payload = io.BytesIO()
    np.savez_compressed(payload, documentation=np.rint(scores.clip(upper=3.95)*64).to_numpy(np.uint8),
                        key_digest=np.array(hashlib.sha256(keys.str.cat(sep='\n').encode()).hexdigest()))
    print('COCONUT documentation matched', int(keys.isin(best.index).sum()), 'of',len(keys),
          'with positive counts for', int(scores.gt(0.).sum()), flush=True)
    return payload.getvalue()


def scoring_bundle(prior, modules=(), files=()):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('casmi/__init__.py','')
        for name in [*MODULES, *modules]:
            archive.write(ROOT/f'casmi/{name}.py',f'casmi/{name}.py')
        for kind in ('direct','forward'):
            name = f'compact_{kind}.npz'
            archive.write(ROOT/'analog_research/compact_models'/name,name)
        if prior is not None:
            archive.writestr('documentation.npz', prior)
        for path, label in files:
            archive.write(path, label)
    return payload.getvalue()


def bootstrap(packed):
    return f'''import base64, hashlib, importlib.metadata, io, json, os, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
inp, out = Path('/kaggle/input'), Path('/kaggle/working')
try:
    version = importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError:
    version = ''
if version.replace('.03.', '.3.') != '2026.3.3':
    abi = f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
    wheel = next(inp.rglob(f'rdkit-2026.3.3-{{abi}}-*.whl'))
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
from rdkit import rdBase, RDLogger
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
RDLogger.DisableLog('rdApp.*')
torch.set_num_threads(2)
data=base64.b64decode({base64.b64encode(packed).decode()!r})
assert hashlib.sha256(data).hexdigest()=={hashlib.sha256(packed).hexdigest()!r}
work=Path('/tmp/catalogue_evidence')
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(work)
sys.path.insert(0,str(work))
from casmi.catalogue_evidence import run
source=next(p.parent for p in inp.rglob('train.parquet') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower())
'''


def build(prior, broad_policy=None, fingerprint=False):
    if broad_policy and fingerprint:
        raise ValueError('These are separate ablations of the original catalogue model')
    folder = 'kaggle_broad_catalogue_evidence' if broad_policy else 'kaggle_catalogue_evidence'
    dest = ROOT/('kaggle_acquisition_fingerprint' if fingerprint else folder)
    dest.mkdir(exist_ok=True)
    modules = ['broad_catalogue'] if broad_policy else []
    if fingerprint:
        modules.append('fingerprint_agreement')
    packed = scoring_bundle(prior, modules)
    weights = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'analog_research/forward480').glob('forward_*.npz')}
    if len(weights)!=2:
        raise ValueError('Both ridge checkpoints are required')
    extra_args = (", chembl=next(inp.rglob('chembl_candidates.parquet')), "
                  f"pubchem=next(inp.rglob('tier2_mass.npy')).parent, broad_policy={broad_policy!r}"
                  if broad_policy else '')
    rerank = '''
    from casmi.fingerprint_agreement import score_candidates, fuse
    features = pd.read_parquet(out/'catalogue_features.parquet')
    checkpoint = next(p for p in inp.rglob('model.pt') if 'casmi-cyril-e112-model' in p.parts)
    scores = score_candidates(features, query, checkpoint)
    original = lists
    lists = fuse(features, scores, 'agreement')
    print('Fingerprint changed first guess on', sum(choices[0]!=original[m][0] for m,choices in lists.items()),
          'of', len(lists), 'molecules', flush=True)
''' if fingerprint else ''
    code = bootstrap(packed) + f'''
ridge=next(p.parent for p in inp.rglob('forward_pos.npz') if 'casmi26-forward-edit-weights' in p.parts)
for name, digest in {weights!r}.items():
    assert hashlib.sha256((ridge/name).read_bytes()).hexdigest()==digest, name
sample=pd.read_csv(source/'sample_submission.csv',dtype=str)
query=pd.read_parquet(source/'test.parquet')
query['molecule_id']=query.molecule_id.astype(str)
assert set(sample.molecule_id)==set(query.molecule_id.astype(str))
with threadpool_limits(limits=2,user_api='blas'):
    lists=run(query,source/'train.parquet',next(inp.rglob('gnps_cc0_trainschema.parquet')),
              next(inp.rglob('coconut_csv_lite-09-2026.csv')),next(inp.rglob('pubchemlite_structures.parquet')),
              work,ridge,out{extra_args})
{rerank}
assert set(lists)==set(sample.molecule_id) and all(0<len(v)<=25 for v in lists.values())
sample['smiles']=sample.molecule_id.map(lambda mid:';'.join(lists[mid]))
sample.to_csv(out/'submission.csv',index=False)
print('Generated',len(sample),'rankings from',len(query),'spectra',flush=True)
'''
    compile(code,'catalogue-scoring','exec')
    credits = '''# Catalogue evidence for molecule identification

The team scores exact-mass candidates with its competition-trained forward, direct and ridge models.
Experimental matches aggregate independent collision conditions. A second channel proposes structures from measured analogues. Public documentation counts supply a natural-product prior.

The reference inputs are the [GNPS community export](https://www.kaggle.com/datasets/aryanawasthiteykik/casmi26-gnps-community-cc0) by aryanawasthiteykik, Chandrasekhar et al.'s [COCONUT 2.0](https://doi.org/10.1093/nar/gkae1063) (CC0), and the [PubChemLite candidate and popularity tables](https://www.kaggle.com/datasets/xjoannax88/casmi-pubchemlite-candidates) curated by xjoannax88 from [PubChemLite for Exposomics](https://doi.org/10.5281/zenodo.22953038) (CC BY 4.0). GNPS measurements are directly contributed CC0 records. Candidate aggregation, weighting, structure edits, model training and inference are team work.'''
    if broad_policy:
        credits += '''

The additional catalogue includes structure records from [ChEMBL, Zdrazil et al.](https://doi.org/10.1093/nar/gkad1004), provided on Kaggle by [olehrcl](https://www.kaggle.com/datasets/olehrcl/casmi26-chembl-candidates). ChEMBL and adaptations of its records in this output are provided under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Our team selects mass-compatible records and computes spectrum scores. The [selected-source PubChem export by ngdminh31](https://www.kaggle.com/datasets/ngdminh31/casmi26-pubchem-tier2-fp-public) provides public-domain standardized structures and source-group flags. The source is [NCBI PubChem](https://doi.org/10.1093/nar/gkae1059).'''
    if fingerprint:
        credits += '''

The spectrum-to-fingerprint network uses [Cyril Goud's CC0 E112 checkpoint](https://www.kaggle.com/datasets/mrcyrilgoud/casmi-cyril-e112-model). The team computes candidate log likelihoods from predicted Morgan bits under each adduct and collision condition. It then combines agreement across conditions with its own retrieval and structural scores, preserving first guesses backed by strong measured spectral matches.'''
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
            cells=[dict(cell_type='markdown',id='sources',metadata={},source=credits.splitlines(True)),
                   dict(cell_type='code',id='rank-molecules',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
    file=dest/'notebook.ipynb'
    file.write_text(json.dumps(nb, ensure_ascii=True,separators=(',',':')),encoding='utf8')
    if file.stat().st_size > 1000000:
        raise ValueError('Notebook source exceeds the Kaggle size limit')
    meta=dict(id='varianceofx/casmi26-catalogue-evidence',title='CASMI26 Catalogue Evidence',code_file='notebook.ipynb',
              language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=False,
              dataset_sources=['metric/rdkit-2026-3-3-wheel','varianceofx/casmi26-forward-edit-weights',
                               'aryanawasthiteykik/casmi26-gnps-community-cc0','xjoannax88/casmi-pubchemlite-candidates',
                               'pri2si17/coconut-natural-products-2026-09'],
              kernel_sources=[],competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    if broad_policy:
        meta.update(id='varianceofx/casmi26-broad-catalogue-evidence', title='CASMI26 Broad Catalogue Evidence')
        meta['dataset_sources'] += ['olehrcl/casmi26-chembl-candidates', 'ngdminh31/casmi26-pubchem-tier2-fp-public']
    if fingerprint:
        meta.update(id='varianceofx/casmi26-acquisition-fingerprint-evidence',title='CASMI26 Acquisition Fingerprint Evidence')
        meta['dataset_sources'].append('mrcyrilgoud/casmi-cyril-e112-model')
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('Scoring notebook',file.stat().st_size,'bytes',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--september',type=Path)
    parser.add_argument('--december',type=Path)
    parser.add_argument('--documentation',type=Path,help='Use an already aligned COCONUT documentation vector')
    parser.add_argument('--broad-policy', choices=['joint','protected'])
    parser.add_argument('--fingerprint',action='store_true')
    args=parser.parse_args()
    if bool(args.september)!=bool(args.december):
        parser.error('Provide both source snapshots to use the documentation prior')
    if args.documentation and args.september:
        parser.error('Choose the aligned vector or the two source snapshots')
    if args.documentation:
        prior=args.documentation.read_bytes()
        with np.load(io.BytesIO(prior), allow_pickle=False) as vec:
            if not np.ptp(vec['documentation']) or len(vec['key_digest'].item()) != 64:
                raise ValueError('Invalid documentation vector')
    else:
        prior=documentation(args.december,args.september) if args.september else None
    build(prior,args.broad_policy,args.fingerprint)
