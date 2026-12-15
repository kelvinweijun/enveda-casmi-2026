"""Freeze a blind TargetMol natural-product panel and an exclusion list for independent fitting."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import PROTON
from casmi.measured_paths import mgf_records
from casmi.scoring_identity import connectivity

DATA = ROOT / 'analog_research'
OUT = DATA / 'targetmol_holdout'


def inventory():
    files = sorted((DATA / 'msnlib').glob('*targetmol_hts_np*msn.mgf'))
    if len(files) != 2:
        raise ValueError('Expected both polarities of the TargetMol MSnLib release')
    known, examples, labels = set(), {}, {}
    aliases, exact = {}, {}
    digests = {}
    for path in files:
        with path.open('rb') as source:
            digests[path.name] = hashlib.file_digest(source, 'sha256').hexdigest()
        for fields, peaks in mgf_records(path):
            raw = fields.get('INCHIAUX', '').split('-')[0]
            smiles = fields.get('SMILES')
            if raw:
                known.add(raw)
            if not smiles:
                continue
            if smiles not in aliases:
                mol = Chem.MolFromSmiles(smiles)
                aliases[smiles] = connectivity(smiles) if mol else None
                exact[smiles] = CalcExactMolWt(mol) if mol else np.nan
            identity = aliases[smiles]
            if not identity:
                continue
            known.add(identity)
            adduct = fields.get('ADDUCT')
            if (fields.get('MSLEVEL') != '2' or fields.get('SPECTYPE') != 'SINGLE_SCAN'
                    or fields.get('QUALITY_CHIMERIC') != 'PASSED' or adduct not in ('[M+H]+', '[M-H]-')):
                continue
            precursor = float(fields['PEPMASS'])
            mass = precursor - PROTON if adduct == '[M+H]+' else precursor + PROTON
            if not 150 <= mass <= 950 or abs(mass - exact[smiles]) > max(.004, 15e-6 * mass):
                continue
            mz, amplitude = peaks.T
            usable = (mz > 0) & (mz < precursor - 1.5) & (amplitude >= .01 * amplitude.max())
            if usable.sum() < 5:
                continue
            energies = json.loads(fields['COLLISION_ENERGY'])
            if len(energies) != 1:
                continue
            energy = float(energies[0])
            # The strongest spectrum at each energy is selected independently of any predictions.
            key = (identity, adduct, energy)
            quality = (int(usable.sum()), fields['USI'])
            if key in examples and examples[key][0] >= quality:
                continue
            examples[key] = (quality, dict(spectrum_id=fields['USI'], adduct=adduct,
                ionization_mode='positive' if adduct == '[M+H]+' else 'negative',
                instrument_type=fields['SOURCE_INSTRUMENT'], precursor_mz=precursor,
                collision_energy_ev=[energy], ms2_mzs=mz.astype('float32'),
                ms2_normalized_intensities=(amplitude / amplitude.max()).astype('float32')))
            labels[identity] = smiles
    return known, examples, labels, digests


def eligible_structures(examples):
    excluded_previous = set()
    for name in ('external_structure_benchmark', 'massbank_external_panel'):
        truth = pd.read_parquet(DATA / name / 'truth.parquet')
        excluded_previous.update(truth.identity)
    polarities = defaultdict(set)
    for identity, adduct, _ in examples:
        if identity not in excluded_previous:
            polarities[identity].add(adduct)
    structured = pd.DataFrame({'identity': sorted(polarities)})
    structured['stratum'] = structured.identity.map(lambda k: '/'.join(sorted(polarities[k])))
    return structured


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    known, examples, labels, digests = inventory()
    structured = eligible_structures(examples)
    ordered = structured.sample(frac=1., random_state=261206).groupby('stratum', sort=True).head(32)
    chosen = dict(zip(ordered.identity, ordered.stratum))
    ids = {k: 'np_' + hashlib.sha256(k.encode()).hexdigest()[:16] for k in chosen}
    query = pd.DataFrame([dict(molecule_id=ids[k], **row) for (k, _, _), (_, row) in examples.items() if k in chosen])
    query = (query.sort_values('spectrum_id').groupby(['molecule_id', 'adduct'], sort=False).head(3)
             .sort_values(['molecule_id', 'spectrum_id']).reset_index(drop=True))
    truths = pd.DataFrame([(ids[k], k, labels[k], group) for k, group in chosen.items()],
                          columns=['molecule_id', 'identity', 'normalized_smiles', 'stratum']).set_index('molecule_id')
    if not known.issuperset(chosen) or set(query.molecule_id) != set(truths.index) or not truths.index.is_unique:
        raise ValueError('TargetMol query and exclusion identities differ')
    query.to_parquet(OUT / 'queries.parquet', index=False)
    truths.to_parquet(OUT / 'truth.parquet')
    (OUT / 'excluded_keys.json').write_text(json.dumps(sorted(known)) + '\n', encoding='utf8')
    details = dict(source='https://zenodo.org/records/11163380', sha256=digests, seed=261206,
                   excluded_raw_and_scorer_keys=len(known), eligible=len(structured), molecules=len(truths),
                   spectra=len(query), strata=truths.stratum.value_counts().to_dict())
    (OUT / 'panel.json').write_text(json.dumps(details, indent=2) + '\n', encoding='utf8')
    print(details, flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    main()
