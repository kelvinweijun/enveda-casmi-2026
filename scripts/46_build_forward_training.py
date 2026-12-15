"""Package a private offline Kaggle GPU fit with all assay and archive identities withheld."""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'kaggle_forward_spectrum_train'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prospective', action='store_true',
                        help='Also withhold the independent 144-molecule generation challenge')
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--site-prior', action='store_true',
                        help='Fit positional preferences on scaffolds outside all research panels')
    method.add_argument('--energy-model', action='store_true',
                        help='Train the collision-energy-conditioned forward model')
    method.add_argument('--isomer-model',action='store_true',
                        help='Fit forward spectra against same-formula negatives using the larger timsTOF source')
    method.add_argument('--direct-model',action='store_true',
                        help='Score spectra and structures with separate embeddings trained on same-formula pairs')
    method.add_argument('--compact', choices=['forward', 'direct'],
                        help='Distill a private forward or matching checkpoint into a small quantized scorer')
    method.add_argument('--fragment-differences', action='store_true',
                        help='Train paired contrastive models with and without inter-fragment mass gaps')
    args = parser.parse_args()
    labels = pd.read_csv(ROOT / 'analog_research/neighbors/evaluation_labels.csv')
    groups = set(map(int, labels.identity_group))
    dest = DEST
    if args.prospective or args.site_prior or args.energy_model or args.isomer_model or args.direct_model or args.compact or args.fragment_differences:
        extra = pd.read_csv(ROOT / 'analog_research/prospective_edits/paired_ranks.csv')
        additions = set(map(int, extra.group))
        if len(additions) != 144 or groups & additions:
            raise ValueError('Independent challenge groups do not satisfy the documented split')
        groups |= additions
        dest = ROOT / 'kaggle_forward_spectrum_strict'
    blocked = sorted(groups)
    modules = ['analogue_neighborhood','forward_spectrum']
    training_import = 'from casmi.forward_spectrum import train_models'
    training_call = "train_models(source, mapping, blocked, out, device='cuda')"
    columns = ['identity_group','inchikey14','smiles']
    receipt = 'forward_training.json'
    sources = []
    setup = ''
    if args.site_prior:
        dest = ROOT / 'kaggle_spectral_site_prior'
        modules = ['site_prior','edit_localization','analogue_neighborhood','chemistry','fragment_evidence','spectral_edits']
        training_import = 'from casmi.site_prior import train_site_prior'
        training_call = "train_site_prior(mapping, blocked, out, device='cuda')"
        columns += ['scaffold_group','libs','mono_mass']
        receipt = 'site_training.json'
    if args.energy_model or args.isomer_model:
        dest = ROOT / ('kaggle_isomer_spectrum_train' if args.isomer_model else 'kaggle_energy_spectrum_train')
        modules.append('energy_spectrum')
        columns.append('scaffold_group')
        training_import = 'from casmi.energy_spectrum import train'
        training_call = "train(source, mapping, blocked, out, device='cuda')"
        if args.isomer_model:
            training_call = "train(source, mapping, blocked, out, device='cuda', cap=460000, epochs=20, hard_isomers=True)"
        receipt = 'energy_training.json'
    if args.direct_model:
        dest=ROOT/'kaggle_direct_isomer_matching'
        modules.extend(['energy_spectrum','isomer_matcher'])
        columns.append('scaffold_group')
        training_import='from casmi.isomer_matcher import train_matcher'
        training_call="train_matcher(source,mapping,blocked,out,device='cuda')"
        receipt='isomer_matcher_training.json'
    if args.compact:
        parent, filename, local = (
            ('training-owner-a/casmi26-isomer-spectrum-training', 'energy_forward.pt', 'isomer_model')
            if args.compact == 'forward' else
            ('training-owner-b/casmi26-direct-isomer-matching', 'isomer_matcher.pt', 'direct_isomer')
        )
        dest = ROOT / f'kaggle_compact_{args.compact}_training'
        sources.append(parent)
        modules.extend(['energy_spectrum', 'isomer_matcher', 'compact_spectral'])
        columns.append('scaffold_group')
        training_import = 'from casmi.compact_spectral import train_compact'
        digest = hashlib.sha256((ROOT / 'analog_research' / local / filename).read_bytes()).hexdigest()
        setup = (f'\nteacher = next(inp.rglob({filename!r}))\n'
                 f'assert hashlib.sha256(teacher.read_bytes()).hexdigest() == {digest!r}\n')
        training_call = f"train_compact(source, mapping, blocked, out, teacher, {args.compact!r}, device='cuda')"
        receipt = f'compact_{args.compact}_training.json'
    if args.fragment_differences:
        dest = ROOT / 'kaggle_fragment_difference_training'
        modules.extend(['energy_spectrum', 'isomer_matcher', 'compact_spectral', 'fragment_differences'])
        columns.append('scaffold_group')
        training_import = 'from casmi.fragment_differences import train'
        training_call = "train(source, mapping, blocked, out, device='cuda')"
        receipt = 'fragment_difference_training.json'
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('casmi/__init__.py', '')
        for name in modules:
            archive.write(ROOT / f'casmi/{name}.py', f'casmi/{name}.py')
    data = bundle.getvalue()
    code = f'''import base64, hashlib, importlib.metadata, io, json, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd
import torch
try:
    current_rdkit = importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError:
    current_rdkit = ''
if current_rdkit.replace('.03.', '.3.') != '2026.3.3':
    abi = f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
    wheel = next(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{{abi}}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
from rdkit import RDLogger, rdBase
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
RDLogger.DisableLog('rdApp.*')
pack = base64.b64decode({base64.b64encode(data).decode()!r})
assert hashlib.sha256(pack).hexdigest() == {hashlib.sha256(data).hexdigest()!r}
src = Path('/tmp/forward_spectrum_src')
with zipfile.ZipFile(io.BytesIO(pack)) as archive:
    archive.extractall(src)
sys.path.insert(0, str(src))
{training_import}
inp, out = Path('/kaggle/input'), Path('/kaggle/working')
source = next(p for p in inp.rglob('train.parquet') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower())
table = next(p for p in inp.rglob('structures.parquet') if p.parent.name == 'casmi26-identity-disjoint-validation-folds')
mapping = pd.read_parquet(table, columns={columns!r})
blocked = {blocked!r}{setup}
assert torch.cuda.is_available(), 'GPU required for this private training run'
fit = {training_call}
report = dict(fit=fit, withheld=len(blocked), withheld_groups=blocked, rdkit=rdBase.rdkitVersion, gpu=torch.cuda.get_device_name(0),
              excluded_sources=fit.get('excluded_sources',['enveda-np-examples','enveda-180']))
(out / {receipt!r}).write_text(json.dumps(report, indent=2))
print(json.dumps(report))
'''
    compile(code, 'private-fit', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': {'name': 'python3',
                    'display_name': 'Python 3', 'language': 'python'}}, cells=[dict(cell_type='code',
                    id='train-forward-model', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))])
    dest.mkdir(exist_ok=True)
    (dest / 'notebook.ipynb').write_text(json.dumps(notebook, ensure_ascii=False) + '\n', encoding='utf8')
    meta = dict(id='training-owner-a/casmi26-forward-spectrum-training', title='CASMI26 Forward Spectrum Training',
                code_file='notebook.ipynb', language='python', kernel_type='notebook', is_private=True,
                enable_gpu=True, enable_internet=False, kernel_sources=sources,
                dataset_sources=['dmitriigluzdov/casmi26-identity-disjoint-validation-folds', 'metric/rdkit-2026-3-3-wheel'],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    if args.site_prior:
        meta.update(id='training-owner-a/casmi26-structural-edit-site-prior', title='CASMI26 Structural Edit Site Prior')
    if args.energy_model:
        meta.update(id='training-owner-a/casmi26-energy-spectrum-training', title='CASMI26 Energy Spectrum Training')
    if args.isomer_model:
        meta.update(id='training-owner-a/casmi26-isomer-spectrum-training',title='CASMI26 Isomer Spectrum Training')
    if args.direct_model:
        meta.update(id='training-owner-b/casmi26-direct-isomer-matching',title='CASMI26 Direct Isomer Matching')
    if args.compact:
        meta.update(id=f'{sources[0].split("/")[0]}/casmi26-compact-{args.compact}-distillation',
                    title=f'CASMI26 Compact {args.compact.title()} Distillation')
    if args.fragment_differences:
        meta.update(id='training-owner-a/casmi26-fragment-difference-training', title='CASMI26 Fragment Difference Training')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
