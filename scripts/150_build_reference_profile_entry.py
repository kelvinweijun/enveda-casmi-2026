"""Package measured cross-instrument reference matching after the scored 0.531 final list."""
import base64
from hashlib import sha256
from importlib import import_module
import inspect
import json
import lzma
from pathlib import Path
import sys
import tempfile

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi import energy_contrasts,fragment_profiles,reference_consensus,scoring_identity,spectrum

match=import_module('143_validate_fragment_profiles')
decision=import_module('149_validate_profile_decisions')
pack=import_module('132_build_pubchem_mass_entry')
DEST=ROOT/'kaggle_fragment_references_531'
SLUG='varianceofx/casmi26-multi-energy-reference-531'


def apply_profiles(work,competition,libmax,train=None):
    path=work/'submission.csv'
    table=pd.read_csv(path,dtype=str,keep_default_na=False)
    if list(table)!=['molecule_id','smiles'] or not table.molecule_id.is_unique:
        raise ValueError('The scored parent did not return a valid submission')
    original=dict(zip(table.molecule_id, table.smiles))
    active={mid for mid,v in libmax.items() if mid in original and v < .825 and ';' in original[mid]}
    columns=['molecule_id','adduct','instrument_type','precursor_mz','collision_energy_ev','ms2_mzs','ms2_normalized_intensities']
    q=pd.read_parquet(competition/'test.parquet',columns=columns)
    q['molecule_id']=q.molecule_id.astype(str)
    if set(q.molecule_id)!=set(original):
        raise ValueError('Challenge and submission molecule inventories differ')
    q=q.loc[q.molecule_id.isin(active)]
    changes={}
    queries,copies=make_queries(q)
    audit=dict(molecules=len(original),weak_lists=len(active),polarity_pairs=len(queries),reference_scans=0,
               copied_scans_removed=0,query_with_reference=0,qualified=0,first_changes=0)
    if queries:
        bank,smiles,stats=collect(queries,copies,competition/'train.parquet' if train is None else train)
        evidence=score_queries(queries,bank,smiles)
        evidence['identity']=evidence.smiles.map({s:connectivity(s) for s in evidence.smiles.unique()})
        evidence=evidence.dropna(subset=['identity'])
        audit.update(stats,query_with_reference=int(evidence.molecule_id.nunique()))
        for mid,g in evidence.groupby('molecule_id',sort=False):
            ranked=aggregate(g)
            key=pick(ranked['ordered'],'ordered')
            if not key:
                continue
            audit['qualified']+=1
            order=original[mid].split(';')
            keys=[connectivity(s) for s in order[:3]]
            if key not in keys[1:] or key==keys[0]:
                continue
            at=keys.index(key)
            result=[order[at],*order[:at],*order[at+1:]]
            if sorted(result)!=sorted(order) or result[3:]!=order[3:] or len(result)>25:
                raise ValueError('The reference vote changed the candidate inventory')
            changes[mid]=';'.join(result)
    if changes:
        table['smiles']=[changes.get(m,s) for m,s in zip(table.molecule_id,table.smiles)]
        temporary=path.with_suffix('.profiles.partial')
        table.to_csv(temporary,index=False)
        temporary.replace(path)
    audit['first_changes']=len(changes)
    (work/'fragment_reference_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    return audit


def scoring_cell():
    headers = '''import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
TAUTOMERS = rdMolStandardize.TautomerEnumerator()
TRAIN = None
'''
    parts = [headers,'ADDUCT = '+repr(energy_contrasts.ADDUCT),'EXTERNAL = '+repr(sorted(match.EXTERNAL)),
             'EXTERNAL = set(EXTERNAL)']
    for f in (reference_consensus.raw_peaks,reference_consensus.signature,spectrum.clean_peaks,
              fragment_profiles.Scan,fragment_profiles.scan,fragment_profiles.align,fragment_profiles.profile,
              fragment_profiles.compare,energy_contrasts.scalar_energy,energy_contrasts.choose_pairs,
              scoring_identity.connectivity,match.make_queries,match.mass_bounds,match.collect,match.score_queries,
              match.aggregate,decision.pick,apply_profiles):
        source=inspect.getsource(getattr(f,'py_func',f))
        parts.append(source.replace('cache=True','cache=False'))
    body='\n\n'.join(parts)
    compile(body,'fragment_profile_package','exec')
    data=base64.b85encode(lzma.compress(body.encode())).decode()
    return f"""import base64 as _fp64, lzma as _fpxz, hashlib as _fph, sys as _fps, types as _fpt
from pathlib import Path as _fpPath
import pandas as _fppd
_fpbody = _fpxz.decompress(_fp64.b85decode({data!r}))
assert _fph.sha256(_fpbody).hexdigest() == {sha256(body.encode()).hexdigest()!r}
_fpmod = _fpt.ModuleType('casmi_fragment_reference_entry')
_fps.modules[_fpmod.__name__] = _fpmod
exec(compile(_fpbody,'casmi_fragment_reference_entry','exec'),_fpmod.__dict__)
_fpwork = _fpPath(ROOT)
_fpe = _fpwork / 'frozen_candidate_evidence.parquet'
_fplm = {{}}
if _fpe.exists():
    _fpframe = _fppd.read_parquet(_fpe,columns=['molecule_id','library_max'])
    _fplm = {{str(m):float(v) for m,v in _fpframe.groupby('molecule_id').library_max.max().items()}}
for _fpm,_fpv in (globals().get('LIB_MAX') or {{}}).items():
    _fplm[str(_fpm)] = max(float(_fpv),_fplm.get(str(_fpm),0.))
if globals().get('IS_RERUN') and not _fplm:
    raise ValueError('The parent did not expose library evidence on the official rerun')
print('Cross-instrument fragment profiles',_fpmod.apply_profiles(_fpwork, _fpPath(COMP), _fplm,
      globals().get('_PROFILE_REPLAY_TRAIN')),flush=True)
"""


def main():
    metadata=json.loads((pack.PARENT/'kernel-metadata.json').read_bytes())
    parent=(pack.PARENT/metadata['code_file']).read_bytes()
    if sha256(parent).hexdigest()!=pack.PARENT_SHA:
        raise ValueError('The scored 0.531 parent changed')
    notebook=json.loads(parent)
    original=[c['source'] for c in notebook['cells'] if c['cell_type']=='code']
    cell=scoring_cell()
    for c in notebook['cells']:
        if c['cell_type']=='code':
            c.update(outputs=[],execution_count=None)
    notebook['cells'] += [dict(cell_type='markdown',id='reference-method',metadata={},source=[
        '## Measured fragment profiles across collision energies\n',
        'The final vote compares paired experimental spectra across instruments in the competition training file. ',
        'A qualifying measured reference can promote the second or third structure in a weak-match list. ',
        'The parent is the scored 0.531 entry by Sanpier with its upstream credits preserved. ',
        '[Longitudinal fragment profiles](https://doi.org/10.1021/acs.analchem.5c01414)']),
        dict(cell_type='code',id='measured-reference-vote',metadata={},source=cell.splitlines(keepends=True),
             outputs=[],execution_count=None)]
    data=json.dumps(notebook,ensure_ascii=False,separators=(',',':')).encode()
    if len(data)>=1048576 or [c['source'] for c in json.loads(data)['cells'] if c['cell_type']=='code'][:-1]!=original:
        raise ValueError('Packaging changed the parent or exceeded the notebook limit')
    DEST.mkdir(exist_ok=True)
    (DEST/'notebook.ipynb').write_bytes(data)
    metadata.update(id=SLUG,title='CASMI26 Multi-energy Reference 531',code_file='notebook.ipynb',is_private=True,
                    enable_internet=False)
    (DEST/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')
    query,_=match.bench.retrieval.panels(True)
    baseline,truth,strengths={},{},{}
    for name,answers,anchor,library in match.bench.sources(True):
        if name in ('development','independent'):
            truth.update(answers.to_dict()); baseline.update(anchor); strengths.update(library)
    with tempfile.TemporaryDirectory() as directory:
        folder=Path(directory)
        query.loc[query.molecule_id.isin(truth)].to_parquet(folder/'test.parquet',index=False)
        pd.DataFrame([(m,';'.join(baseline[m])) for m in truth],columns=['molecule_id','smiles']).to_csv(
            folder/'submission.csv',index=False)
        full_cell=''.join(json.loads((DEST/'notebook.ipynb').read_bytes())['cells'][-1]['source'])
        exec(compile(full_cell,'packaged_fragment_reference','exec'),dict(ROOT=folder,COMP=folder,LIB_MAX=strengths,
             IS_RERUN=True,_PROFILE_REPLAY_TRAIN=match.TRAIN))
        guesses=pd.read_csv(folder/'submission.csv').set_index('molecule_id').smiles.to_dict()
        expected=pd.concat([pd.read_parquet(match.OUT/(n+'_near.parquet')).present_ordered for n in ('development','independent')])
        grades=pd.Series({m:scoring_identity.scored_rank(v.split(';'),truth[m]) for m,v in guesses.items()})
        if set(grades.index)!=set(expected.index) or not grades.eq(expected.reindex(grades.index)).all():
            raise ValueError('The packaged library search did not reproduce all native ranks')
        audit=json.loads((folder/'fragment_reference_audit.json').read_bytes())
    audit.update(parent_sha256=pack.PARENT_SHA,entry_sha256=sha256(data).hexdigest(),verified_ranks=len(grades))
    (match.OUT/'packaged_replay.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print('Verified private scoring notebook',audit,flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
