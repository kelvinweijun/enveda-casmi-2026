"""Package a private benchmark of BRICS side-chain substitutions from measured analogues."""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'kaggle_sidechain_validation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shadow-control',action='store_true')
    args=parser.parse_args()
    prior = pd.read_csv(ROOT/'analog_research/neighbors/evaluation_labels.csv')
    old = sorted(set(map(int,prior.identity_group)))
    challenge = pd.read_csv(ROOT/'analog_research/prospective_edits/paired_ranks.csv')
    expanded = pd.read_csv(ROOT/'analog_research/energy_references/screening_ranks.csv').set_index('molecule_id')
    expected = list(map(int,challenge.group))
    fixed = None
    dest=OUT
    sources=[]
    hashes={}
    package=['analogue_neighborhood','assay_panel','chemistry','fragment_swaps','scoring_identity']
    if args.shadow_control:
        dest=ROOT/'kaggle_sidechain_shadow_control'
        q=pd.read_parquet(ROOT/'anchor_control_results/shadow509/effective_query_spectra.parquet',
                          columns=['molecule_id','spectrum_id','precursor_mz'])
        fixed=list(q.itertuples(index=False,name=None))
        expanded = pd.read_csv(ROOT/'analog_research/screening_forward_edits/archive_and_shadow_ranks.csv').set_index('molecule_id')
        expanded=expanded.rename(columns={'real_blend':'real'})
        package.append('forward_spectrum')
        sources=['training-owner-a/casmi26-side-chain-validation','training-owner-a/casmi26-forward-spectrum-training']
        for folder,name in [('sidechain','side_chains.parquet'),('forward480','forward_pos.npz'),('forward480','forward_neg.npz')]:
            hashes[name]=hashlib.sha256((ROOT/'analog_research'/folder/name).read_bytes()).hexdigest()
    misses = sorted(expanded.index[expanded.real.eq(0)])
    compressed = io.BytesIO()
    with zipfile.ZipFile(compressed,'w',zipfile.ZIP_DEFLATED) as archives:
        archives.writestr('casmi/__init__.py','')
        for name in package:
            path=f'casmi/{name}.py'
            archives.write(ROOT/path,path)
    pack=compressed.getvalue()
    payload=f'''import base64, hashlib, importlib.metadata, io, json, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
inp, out = Path('/kaggle/input'), Path('/kaggle/working')
assert out.is_dir()
try:
    rdkit_version = importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError:
    rdkit_version = ''
if rdkit_version.replace('.03.', '.3.') != '2026.3.3':
    abi = f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
    wheel = next(inp.rglob(f'rdkit-2026.3.3-{{abi}}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
from rdkit import RDLogger, rdBase
assert rdBase.rdkitVersion == '2026.03.3'
RDLogger.DisableLog('rdApp.*')
code = base64.b64decode({base64.b64encode(pack).decode()!r})
assert hashlib.sha256(code).hexdigest() == {hashlib.sha256(pack).hexdigest()!r}
src = Path('/tmp/casmi_sidechain_benchmark')
with zipfile.ZipFile(io.BytesIO(code)) as z:
    z.extractall(src)
sys.path.insert(0,str(src))
from casmi.analogue_neighborhood import search
from casmi.assay_panel import indexed_assays, sample_assays
from casmi.fragment_swaps import inventory, propose
from casmi.scoring_identity import connectivity
train = next(p for p in inp.rglob('train.parquet') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower())
table = next(p for p in inp.rglob('structures.parquet') if p.parent.name == 'casmi26-identity-disjoint-validation-folds')
catalog = pd.read_parquet(table,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
old = set({old!r})
fixed = {fixed!r}
expected_hashes = {hashes!r}
if fixed is None:
    query, truth = sample_assays(train,catalog,old)
    assert truth.group.tolist()=={expected!r}
else:
    query, truth = indexed_assays(train,catalog,fixed)
    assert len(truth)==96 and set(truth.group).issubset(old)
blocked = old | set({expected!r})
assert len(blocked)==480
if fixed is None:
    ref_fragments, fit = inventory(catalog,blocked)
    ref_fragments.to_parquet(out/'side_chains.parquet',index=False)
else:
    inventory_path = next(inp.rglob('side_chains.parquet'))
    assert hashlib.sha256(inventory_path.read_bytes()).hexdigest()==expected_hashes[inventory_path.name]
    ref_fragments = pd.read_parquet(inventory_path)
    fit = dict(side_chains=len(ref_fragments), reused_inventory=True, blocked_groups=480)
adducts = query.loc[query.adduct.isin(('[M+H]+','[M-H]-'))].copy()
hits, matching = search(train,catalog,adducts,blocked,include_screen=True)
assert not ((set(hits.reference)|set(hits.control)) & blocked)
control = hits.loc[hits.control>=0].copy()
control['reference'] = control.control
truth = truth.set_index('molecule_id')
for label, evidence in [('true_spectrum',hits),('matched_control',control)]:
    proposals = propose(query,evidence,catalog,ref_fragments)
    if fixed is not None and label=='true_spectrum':
        from casmi.forward_spectrum import score_model
        weights = next(p.parent for p in inp.rglob('forward_pos.npz') if (p.parent/'forward_neg.npz').is_file())
        for name in ('forward_pos.npz','forward_neg.npz'):
            assert hashlib.sha256((weights/name).read_bytes()).hexdigest()==expected_hashes[name]
        candidates = {{m:g.smiles.tolist() for m,g in proposals.groupby('molecule_id')}}
        predicted = score_model(candidates,query,weights,with_control=False)
        proposals = proposals.merge(predicted[['molecule_id','smiles','analogue']],on=['molecule_id','smiles'],
                                    validate='one_to_one')
        proposals['score'] += .20*proposals.analogue
        proposals = proposals.sort_values(['molecule_id','score','smiles'],ascending=[True,False,True])
    proposals.to_parquet(out/f'{{label}}_sidechain_proposals.parquet',index=False)
    found = {{}}
    for mid, values in proposals.groupby('molecule_id'):
        already = set()
        for s in values.smiles:
            key = connectivity(s)
            if not key or key in already:
                continue
            already.add(key)
            if key==truth.at[mid,'truth']:
                found[mid]=len(already)
                break
            if len(already)==25:
                break
    truth[label] = pd.Series(found).reindex(truth.index).fillna(0).astype('int64')
record = dict(inventory=fit,reference_matching=matching,molecules=len(truth),by_source={{}})
misses = set({misses!r})
for source,part in truth.groupby('source'):
    reference = 1/part.matched_control.replace(0,np.inf)
    proposed = 1/part.true_spectrum.replace(0,np.inf)
    delta = (proposed-reference).to_numpy()
    rng = np.random.default_rng(261127)
    sampled = delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
    record['by_source'][source]=dict(n=len(part),top25=int(part.true_spectrum.gt(0).sum()),
        top1=int(part.true_spectrum.eq(1).sum()),control_top25=int(part.matched_control.gt(0).sum()),
        new_top25=int((part.index.isin(misses)&part.true_spectrum.gt(0)).sum()),mrr25=float(proposed.mean()),
        control_mrr25=float(reference.mean()),ci95=np.quantile(sampled,[.025,.975]).tolist())
truth.drop(columns=['truth']).to_csv(out/'sidechain_ranks.csv')
(out/'sidechain_report.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
'''
    compile(payload,'side-chain-assay','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','name':'python3',
                  'language':'python'}},cells=[dict(cell_type='code',id='sidechain-assays',metadata={},
                    execution_count=None,outputs=[],source=payload.splitlines(True))])
    meta=dict(id='training-owner-a/casmi26-side-chain-validation',title='CASMI26 Side Chain Validation',
              code_file='notebook.ipynb',kernel_type='notebook',language='python',is_private=True,
              enable_gpu=False,enable_internet=False,kernel_sources=sources,
              dataset_sources=['dmitriigluzdov/casmi26-identity-disjoint-validation-folds','metric/rdkit-2026-3-3-wheel'],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    if args.shadow_control:
        meta.update(id='training-owner-a/casmi26-side-chain-shadow-control',title='CASMI26 Side Chain Shadow Control')
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_text(json.dumps(notebook)+'\n',encoding='utf8')
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
