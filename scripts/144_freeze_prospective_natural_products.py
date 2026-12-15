"""Freeze previously unused natural products for a prospective candidate-ranking test."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.diagnostic_fingerprints import load_models
from casmi.isomer_disagreement import formula
from casmi.scoring_identity import connectivity

DATA = ROOT / 'analog_research'
OUT = DATA / 'prospective_natural_products'
previous = import_module('113_targetmol_holdout')


def freeze():
    known, scans, smiles, digests = previous.inventory()
    old = pd.read_parquet(previous.OUT/'truth.parquet')
    if json.loads((previous.OUT/'panel.json').read_bytes())['sha256'] != digests:
        raise ValueError('The external spectral release changed')
    original_keys = set(json.loads((previous.OUT/'excluded_keys.json').read_bytes()))
    if original_keys != known:
        raise ValueError('The fingerprint training exclusions did not cover this release')
    ids = previous.eligible_structures(scans)
    historical = pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet').answer
    others = [pd.read_parquet(DATA/f/'truth.parquet').normalized_smiles for f in
              ('massbank_external_panel','external_structure_benchmark')]
    used = pd.concat([old.normalized_smiles, historical, *others])
    ids = ids.loc[~ids.identity.isin({connectivity(s) for s in used})].copy()
    ids['formula'] = ids.identity.map(lambda k: formula(smiles[k]))
    ids = ids.loc[~ids.formula.isin({formula(s) for s in used}) & ids.formula.notna()]
    # Select without looking at rankings. One independently measured structure per formula.
    ids = ids.sample(frac=1., random_state=261211).drop_duplicates('formula')
    selected = ids.groupby('stratum', sort=True).head(40).copy()
    if selected.stratum.value_counts().to_dict() != {key:40 for key in old.stratum.unique()}:
        raise ValueError('There are too few unused formulas in a polarity stratum')
    selected['normalized_smiles'] = selected.identity.map(smiles)
    selected['molecule_id'] = selected.identity.map(lambda k:'pnp_'+sha256(k.encode()).hexdigest()[:16])
    selected = selected.set_index('molecule_id').sort_index()
    names = dict(zip(selected.identity, selected.index))
    q = pd.DataFrame([dict(molecule_id=names[k], **row) for (k, _, _), (_, row) in scans.items() if k in names])
    q = (q.sort_values('spectrum_id').groupby(['molecule_id','adduct'],sort=False).head(3)
         .sort_values(['molecule_id','spectrum_id']).reset_index(drop=True))
    if set(q.molecule_id) != set(selected.index) or not selected.formula.is_unique:
        raise ValueError('The prospective panel lost a molecule or repeated a formula')
    q.to_parquet(OUT/'queries.parquet',index=False)
    selected.to_parquet(OUT/'truth.parquet')
    (OUT/'excluded_keys.json').write_text(json.dumps(sorted(known))+'\n',encoding='utf8')
    digest = sha256('\n'.join(selected.index).encode()).hexdigest()
    report = dict(seed=261211, spectra=len(q), molecules=len(selected), formula_count=selected.formula.nunique(),
                  eligible_after_formula_exclusion=len(ids), excluded_sources=['first TargetMol panel','GNPS',
                  'MassBank','native archive','native development','native independent'], source_sha256=digests,
                  panel_sha256=digest, strata=selected.stratum.value_counts().to_dict())
    (OUT/'panel.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Frozen',len(selected),'molecules',len(q),'scans',digest[:12],flush=True)
    return q


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(OUT/'queries.parquet') if (OUT/'panel.json').exists() else freeze()
    if not (OUT/'anchors.json').exists():
        retrieval = import_module('115_validate_diagnostic_fingerprints')
        result = retrieval.retrieve_query('TargetMol', q, load_models(DATA/'diagnostic_fingerprints'))
        output = OUT/'anchors.partial'
        output.write_text(json.dumps(result)+'\n',encoding='utf8')
        output.replace(OUT/'anchors.json')
    print('Natural-product catalogue rankings ready',q.molecule_id.nunique(),flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
