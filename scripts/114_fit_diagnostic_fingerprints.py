"""Fit sparse fragment-to-substructure evidence after removing each evaluation identity and its aliases."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import index_spectra, reference_rows
from casmi.diagnostic_fingerprints import POLARITIES, bit_matrix, fit_map
from casmi.scoring_identity import connectivity

DATA = ROOT / 'analog_research'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
IDENTITIES = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
OUT = DATA / 'diagnostic_fingerprints'


def holdout():
    keys = set(json.loads((DATA / 'targetmol_holdout/excluded_keys.json').read_bytes()))
    for cohort in ('external_structure_benchmark', 'massbank_external_panel'):
        truth = pd.read_parquet(DATA / cohort / 'truth.parquet')
        keys.update(truth.identity)
        keys.update(Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in truth.normalized_smiles)
    archive = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
    for s in archive.answer.unique():
        keys.add(connectivity(s))
        keys.add(Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14])
    keys.discard(None)
    return keys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--per-polarity', type=int, default=60000)
    cli.add_argument('--native', action='store_true', help='Compare mass- and formula-matched models on Enveda timsTOF')
    args = cli.parse_args()
    if args.per_polarity < 1:
        cli.error('per-polarity must be positive')
    directory = DATA / 'native_fingerprints' if args.native else OUT
    directory.mkdir(exist_ok=True, parents=True)
    mapping = pd.read_parquet(IDENTITIES, columns=['inchikey14', 'identity_group', 'scorer_key', 'smiles', 'formula'])
    keys = holdout()
    excluded = set(mapping.loc[mapping.inchikey14.isin(keys) | mapping.scorer_key.isin(keys), 'identity_group'])
    canonical = mapping.sort_values(['identity_group', 'inchikey14']).drop_duplicates('identity_group')
    canonical = canonical.set_index('identity_group')
    pool = reference_rows(TRAIN, mapping, excluded, set(POLARITIES.values()), include_screen=args.native,
                          source_names={'enveda-180'} if args.native else None)
    samples = [group.sample(min(len(group), args.per_polarity), random_state=261206) for _, group in pool.groupby('adduct', observed=True)]
    selected = pd.concat(samples).sort_index()
    if args.native:
        selected['formula'] = selected.identity_group.map(canonical.formula)
        size = selected.groupby(['adduct', 'formula'], observed=True).identity_group.transform('nunique')
        selected = selected.loc[size.ge(2)]
    if selected.identity_group.isin(excluded).any() or selected.duplicated(['identity_group', 'adduct']).any():
        raise ValueError('Holdout or duplicate identity in selected training spectra')
    print('Reading', len(selected), 'experimental spectra after excluding', len(excluded), 'identity groups', flush=True)
    bank = index_spectra(TRAIN, selected)
    report = dict(excluded_groups=len(excluded), excluded_keys=len(keys), seed=261206, per_polarity_cap=args.per_polarity,
                  blocked_key_sha256=hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest(), models={})
    for name, adduct in POLARITIES.items():
        mask = selected.adduct.eq(adduct).to_numpy()
        meta = selected.loc[mask]
        fingerprints = bit_matrix(meta.identity_group.map(canonical.smiles))
        fit = fit_map(bank[mask], fingerprints, meta.precursor_mz.to_numpy())
        if not fit.nnz:
            raise ValueError('No supported fragment associations for ' + name)
        sparse.save_npz(directory / (name + '.npz'), fit)
        report['models'][name] = dict(molecules=len(meta), supported_bins=int((np.diff(fit.indptr) > 0).sum()),
                                     associations=int(fit.nnz))
        print(name, report['models'][name], flush=True)
        if args.native:
            matched = fit_map(bank[mask], fingerprints, meta.precursor_mz.to_numpy(), formulas=meta.formula.to_numpy())
            matched_dir = directory / 'formula'
            matched_dir.mkdir(exist_ok=True)
            sparse.save_npz(matched_dir / (name + '.npz'), matched)
            report['models'][name].update(distinct_formulas=int(meta.formula.nunique()), matched_links=int(matched.nnz))
    report['training_source'] = 'enveda-180' if args.native else 'non-Enveda competition sources'
    selected[['inchikey14', 'identity_group', 'adduct']].to_parquet(directory / 'fitted_identities.parquet')
    (directory / 'fit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
