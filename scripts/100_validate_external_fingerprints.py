"""Package a blind external-spectrum replay and grade its frozen rankings after the run."""
import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
build = import_module('90_build_catalogue_submission')
external = import_module('99_external_structure_benchmark')


def build_notebook():
    directory = ROOT/'kaggle_external_structure_validation'
    directory.mkdir(exist_ok=True)
    queries = external.OUT/'queries.parquet'
    truth = pd.read_parquet(external.OUT/'truth.parquet')
    excluded = sorted(set(truth.identity))
    if set(truth.index)!=set(pd.read_parquet(queries,columns=['molecule_id']).molecule_id):
        raise ValueError('External holdout is incomplete')
    table = ROOT/'analog_research/catalogue_engine_replay/documentation.npz'
    packed = build.scoring_bundle(table.read_bytes(), ['fingerprint_agreement'],[(queries,'external_queries.parquet')])
    pins = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'analog_research/forward480').glob('forward_*.npz')}
    code = build.bootstrap(packed) + f'''
from casmi.fingerprint_agreement import score_candidates, fuse
query=pd.read_parquet(work/'external_queries.parquet')
assert list(set(query.columns)&{{'normalized_smiles','identity','inchikey14','answer'}})==[]
excluded=set({excluded!r})
ridge=next(p.parent for p in inp.rglob('forward_pos.npz')
           if hashlib.sha256(p.read_bytes()).hexdigest()=={pins['forward_pos.npz']!r})
for name,digest in {pins!r}.items():
    assert hashlib.sha256((ridge/name).read_bytes()).hexdigest()==digest
checkpoint=next(p for p in inp.rglob('model.pt') if 'casmi-cyril-e112-model' in p.parts)
with threadpool_limits(limits=2,user_api='blas'):
    baseline=run(query,source/'train.parquet',next(inp.rglob('gnps_cc0_trainschema.parquet')),
                 next(inp.rglob('coconut_csv_lite-09-2026.csv')),next(inp.rglob('pubchemlite_structures.parquet')),
                 work,ridge,out,withheld_reference_identities=excluded)
    features=pd.read_parquet(out/'catalogue_features.parquet')
    projections=score_candidates(features,query,checkpoint,with_control=True,
                                 device='cuda' if torch.cuda.is_available() else 'cpu')
    arms={{'baseline':baseline,**{{channel:fuse(features,projections,channel)
          for channel in ('fingerprint','agreement','agreement_control')}}}}
    assert all(set(x)==set(query.molecule_id) for x in arms.values())
    (out/'rankings.json').write_text(json.dumps(arms))
    projections.to_parquet(out/'fingerprint_scores.parquet',index=False)
    print(len(baseline),'blind external test rankings per arm',flush=True)
'''
    compile(code,'external-structure-validation','exec')
    credit = ('# External structure validation\n\nThe team holds out measured GNPS structures absent from competition '
              'training, removes matching spectral references, and runs the four fixed comparisons. The independent '
              'spectrum-to-fingerprint checkpoint is [Cyril Goud’s CC0 E112 release]'
              '(https://www.kaggle.com/datasets/mrcyrilgoud/casmi-cyril-e112-model). '
              'The team supplies condition-level agreement, the retrieval methods, donor controls and evaluation. '
              'Reference sources are the CC0 GNPS export and COCONUT 2.0, and the CC BY 4.0 PubChemLite collection. '
              'Solution structures are kept outside this notebook.')
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
            cells=[dict(cell_type='markdown',metadata={},id='benchmark',source=credit.splitlines(True)),
                   dict(cell_type='code',metadata={},id='blind-ranks',execution_count=None,outputs=[],source=code.splitlines(True))])
    f=directory/'notebook.ipynb'
    f.write_text(json.dumps(nb,separators=(',',':')),encoding='utf8')
    if f.stat().st_size>=1048576:
        raise ValueError('Kaggle notebook would exceed 1 MiB')
    meta=dict(id='training-owner-a/casmi26-external-structure-validation',title='CASMI26 External Structure Validation',
              code_file=f.name,language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=False,
              dataset_sources=['metric/rdkit-2026-3-3-wheel','aryanawasthiteykik/casmi26-gnps-community-cc0',
                               'xjoannax88/casmi-pubchemlite-candidates','pri2si17/coconut-natural-products-2026-09',
                               'mrcyrilgoud/casmi-cyril-e112-model'],
              kernel_sources=['training-owner-a/casmi26-forward-spectrum-training'],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    (directory/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print(len(truth),'held-out compounds,',f.stat().st_size,'notebook bytes',flush=True)


def grade():
    out=external.OUT
    truth=pd.read_parquet(out/'truth.parquet')
    arms=json.loads((out/'rankings.json').read_bytes())
    results={}
    ranks=pd.DataFrame(index=truth.index)
    for name, predictions in arms.items():
        if set(predictions)!=set(truth.index):
            raise ValueError('Incomplete output')
        rows,results[name]=external.summarize(truth,predictions)
        ranks[name]=rows['rank']
    rr=(1./ranks.replace(0,np.inf))
    rng=np.random.default_rng(261204)
    boot=rng.integers(len(rr),size=(8000,len(rr)))
    for name in arms:
        change=rr[name]-rr.baseline
        results[name]['paired']={'delta':float(change.mean()),'improved':int(change.gt(0).sum()),
                                 'regressed':int(change.lt(0).sum()),
                                 'ci95':np.quantile(change.to_numpy()[boot].mean(axis=1),[.025,.975]).tolist()}
    ranks.join(truth[['stratum','library','instrument_type']]).to_parquet(out/'confirmed_ranks.parquet')
    (out/'fingerprint_report.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print({k:(v['all'],v['paired']) for k,v in results.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['build','grade'])
    args=cli.parse_args()
    build_notebook() if args.action=='build' else grade()
