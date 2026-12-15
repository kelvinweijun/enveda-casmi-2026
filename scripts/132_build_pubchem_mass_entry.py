"""Build and verify the precursor-aware PubChem search on the scored 0.531 notebook."""
import ast
import base64
import hashlib
import inspect
import json
import lzma
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.precursor_likelihood import precursor_priority

PARENT = ROOT / 'kaggle_sanpier531_final'
DEST = ROOT / 'kaggle_pubchem_precursor_priority_531'
PARENT_SHA = '266918c6cc6284dadb3c9c4c7dc36ff913508ca76e2efc615a132f3aef06d5e9'
SLUG = 'varianceofx/casmi26-pubchem-precursor-priority-531'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected number of matches for ' + old[:48])
    return text.replace(old, new, 1)


def assignment(source, name):
    matches = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    if len(matches) != 1:
        raise ValueError('Unexpected assignment for ' + name)
    return matches[0]


def value(source, name):
    return ast.literal_eval(assignment(source, name).value)


def set_value(source, name, new):
    node = assignment(source, name)
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [name + ' = ' + repr(new) + '\n']
    return ''.join(lines)


def unpack(outer):
    loader = outer['cells'][7]['source']
    encoded, = re.findall(r"b85decode\('([^']+)'\)", loader)
    code = lzma.decompress(base64.b85decode(encoded))
    expected, = re.findall(r"hexdigest\(\) == '([a-f0-9]{64})'", loader)
    if digest(code) != expected:
        raise ValueError('Compressed parent cell did not pass its checksum')
    source = code.decode('utf8')
    frozen = base64.b64decode(value(source, 'FROZEN_B64'), validate=True)
    if digest(frozen) != value(source, 'FROZEN_SHA256'):
        raise ValueError('Nested notebook did not pass its checksum')
    return loader, source, json.loads(frozen)


def patched_worker(worker):
    # All source stores have aligned neutral masses, including the supplemental shards.
    fields = "{key: [] for key in ('ls','lp','sm','np','lotus','syn','src_observed')}"
    worker = replace_once(worker, fields, fields.replace("('ls'", "('mass','ls'"))
    worker = replace_once(worker, '    order = np.argsort(-sc, kind=\'stable\')',
                          "    priority = precursor_priority(sc, float(target), window_priors['mass'][idx])\n"
                          "    order = np.argsort(-priority, kind='stable')")
    worker = replace_once(worker, "    diag['n_listed'] = len(out)", """    old_key = None
    if out_k:
        for j in np.argsort(-sc, kind='stable'):
            candidate = key(j)
            if candidate is not None and candidate not in _W['pool_keys']:
                old_key = candidate
                break
    diag['mass_scored'] = len(idx)
    diag['mass_head_changed'] = bool(out_k and out_k[0] != old_key)
    diag['n_listed'] = len(out)""")
    return worker + '\n\n' + inspect.getsource(precursor_priority)


def patch_cell(source):
    worker = patched_worker(value(source, 'V17_PATCH'))
    runner = replace_once(value(source, 'RUNNER'), ' **extra[mid])',
                          " mass_scored=d.get('mass_scored', 0), mass_head_changed=d.get('mass_head_changed', False), **extra[mid])")
    source = set_value(set_value(source, 'V17_PATCH', worker), 'RUNNER', runner)
    source += """
_mass_audit = dict(queries=len(PC), with_candidates=sum(bool(p['pc']) for p in PC.values()),
                   candidates_scored=sum(p['mass_scored'] for p in PC.values()),
                   changed_database_leaders=sum(p['mass_head_changed'] for p in PC.values()))
Path('/kaggle/working/pubchem_mass_audit.json').write_text(json.dumps(_mass_audit))
print('PubChem precursor likelihood audit', _mass_audit, flush=True)
"""
    compile(source, 'packaged-pubchem-cell', 'exec')
    compile(runner, 'packaged-runner', 'exec')
    compile(worker, 'packaged-worker', 'exec')
    return source


def fixture(worker, extra_functions=(), constants=None):
    def store(name, masses, smiles, popularity):
        raw = b''.join(s.encode('ascii') for s in smiles)
        return dict(name=name, mass=np.array(masses), off=np.cumsum([0, *map(len, smiles)]),
                    buf=np.frombuffer(raw, np.uint8), ls=np.array(popularity))

    # The masses are synthetic. The actual search, prior assembly, sorting,
    # uniqueness and pool-exclusion code execute on three independent stores.
    stores = [store('tier', [100., 100.0008], ['CCN', 'CCO'], [1., 2.]),
              store('delta', [100.0001], ['CO'], [99.]), store('growth', [], [], [])]
    chem = SimpleNamespace(raw_fingerprint=lambda s: np.ones(1), score_key=lambda s: s)
    context = dict(np=np, time=time, PC_N1=5000, K=25, PPM=15., _POP_LAM=.15, _POP_UNION=200,
                   _W=dict(chem=chem, Chem=Chem, ecfp4=rdFingerprintGenerator.GetMorganGenerator(fpSize=128),
                           raw_e=[0], sel_e=[0], bits=[0], pool_keys={'CO'}, ls=True, pc_stores=stores))
    nodes = [node for node in ast.parse(worker).body if isinstance(node, ast.FunctionDef)
             and node.name in ('probe_one', '_window_bundle', 'precursor_priority', *extra_functions)]
    if constants:
        context.update(constants)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'verified-worker-functions', 'exec'), context)
    _, names, _, keys, diagnostics = context['probe_one'](('test', 100., np.ones(1)))
    if names != keys or diagnostics['fz_top'] != 1. or diagnostics['n_listed'] != 2:
        raise ValueError('The search failed its fingerprint and pool checks')
    return names, diagnostics


def build_entry(patches, verify, destination, slug, title):
    metadata = json.loads((PARENT / 'kernel-metadata.json').read_bytes())
    raw = (PARENT / metadata['code_file']).read_bytes()
    if digest(raw) != PARENT_SHA:
        raise ValueError('The scored parent changed')
    outer = json.loads(raw)
    loader, inner, frozen = unpack(outer)
    for index, transform in patches.items():
        source = ''.join(frozen['cells'][index]['source'])
        frozen['cells'][index]['source'] = transform(source).splitlines(keepends=True)
    serialized = json.dumps(frozen, ensure_ascii=False, separators=(',', ':')).encode()
    updated_inner = set_value(set_value(inner, 'FROZEN_B64', base64.b64encode(serialized).decode()),
                              'FROZEN_SHA256', digest(serialized)).encode()
    original_payload, = re.findall(r"b85decode\('([^']+)'\)", loader)
    new_payload = base64.b85encode(lzma.compress(updated_inner)).decode()
    outer['cells'][7]['source'] = replace_once(replace_once(loader, original_payload, new_payload),
                                               digest(inner.encode()), digest(updated_inner))
    for cell in outer['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    result = json.dumps(outer, ensure_ascii=False, separators=(',', ':')).encode()
    if len(result) > 1048576:
        raise ValueError('Kaggle notebook size limit exceeded')
    rebuilt = json.loads(result)
    _, _, round_trip = unpack(rebuilt)
    _, _, prior = unpack(json.loads(raw))
    if [j for j,(a,b) in enumerate(zip(prior['cells'],round_trip['cells'], strict=True)) if a != b] != sorted(patches):
        raise ValueError('Unexpected change to the nested pipeline')
    if [j for j,(a,b) in enumerate(zip(json.loads(raw)['cells'],rebuilt['cells'], strict=True))
        if a['source'] != b['source']] != [7]:
        raise ValueError('Unexpected change to the outer scoring program')
    verify(prior, round_trip)
    destination.mkdir(exist_ok=True)
    (destination / 'notebook.ipynb').write_bytes(result)
    metadata.update(id=slug, title=title, code_file='notebook.ipynb', is_private=True, enable_internet=False)
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')
    print('Verified embedded worker and scored parent.', 'Notebook bytes', len(result), 'SHA256', digest(result))


def verify_mass(prior, round_trip):
    before, old = fixture(value(''.join(prior['cells'][34]['source']), 'V17_PATCH'))
    after, new = fixture(value(''.join(round_trip['cells'][34]['source']), 'V17_PATCH'))
    if (before != ['CCO', 'CCN'] or after != ['CCN', 'CCO'] or new['mass_scored'] != 3
            or not new['mass_head_changed'] or old['promotion_evidence'] != new['promotion_evidence']):
        raise ValueError('The encoded worker failed the end-to-end precursor and promotion check')


if __name__ == '__main__':
    build_entry({34:patch_cell}, verify_mass, DEST, SLUG, 'CASMI26 PubChem Precursor Priority 531')
