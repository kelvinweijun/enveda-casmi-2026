"""Measure which mass-compatible catalogues contain the 68 blind external answers."""
import json
import pickletools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import neutral_mass

DATA = ROOT / 'analog_research'
PANEL = DATA / 'external_structure_benchmark'


def tier_matches(directory, target_keys):
    """Read the first NumPy object array, without loading the millions of SMILES."""
    mass = np.load(directory / 'tier2_mass.npy', mmap_mode='r', allow_pickle=False)
    hits = []
    active = False
    count = 0
    with (directory / 'tier2_meta.pkl').open('rb') as handle:
        for op, value, _ in pickletools.genops(handle):
            if not active:
                if op.name == 'EMPTY_LIST':
                    active = True
                continue
            if op.name in ('TUPLE', 'BUILD'):
                break
            if op.name in ('MARK','MEMOIZE','FRAME','APPEND','APPENDS'):
                continue
            if op.name != 'SHORT_BINUNICODE' or len(value) != 14 or not value.isalpha() or not value.isupper():
                raise ValueError(f'Unexpected PubChem connectivity field at position {count}')
            if value in target_keys:
                hits.append((value, float(mass[count])))
            count += 1
    if count != len(mass):
        raise ValueError(f'PubChem mass and identity records differ: {len(mass)} vs {count}')
    return hits


def main():
    truth = pd.read_parquet(PANEL / 'truth.parquet')
    query = pd.read_parquet(PANEL / 'queries.parquet')
    query['mass'] = neutral_mass(query.precursor_mz.to_numpy(), query.adduct.to_numpy())
    # Only H+ and H- are present in the frozen blind panel. Mirror production's
    # equally weighted per-adduct medians and verify all adducts agree.
    centers = query.groupby(['molecule_id','adduct']).mass.median()
    mass = centers.groupby(level=0).mean()
    if not ((centers - centers.index.get_level_values(0).map(mass)).abs() <= .004).all():
        raise ValueError('External adducts have conflicting mass estimates')
    display_keys = truth.normalized_smiles.map(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14])
    targets = {}
    for mid in truth.index:
        for key in {truth.at[mid, 'identity'], display_keys.at[mid]}:
            targets.setdefault(key, []).append(mid)

    results = pd.DataFrame(index=truth.index)
    def record(source, matches):
        accepted = set()
        for key, exact in matches:
            for mid in targets[key]:
                if abs(mass.at[mid] - exact) <= max(.004, 15e-6 * mass.at[mid]):
                    accepted.add(mid)
        results[source] = results.index.isin(accepted)

    def selected(frame, keys, masses):
        return list(zip(frame.loc[keys.isin(targets), keys.name], frame.loc[keys.isin(targets), masses]))

    hits = []
    key, mz = 'standard_inchi_key', 'exact_molecular_weight'
    for frame in pd.read_csv(next((DATA/'coconut_reference').glob('*.csv')), usecols=[key,mz], chunksize=50000):
        frame[key] = frame[key].str[:14]
        hits.extend(selected(frame, frame[key], mz))
    record('COCONUT', hits)
    for name, path, key, mz in (
        ('PubChemLite','pubchemlite_reference/pubchemlite_structures.parquet','key','exact_mass'),
        ('ChEMBL','chembl_reference/chembl_candidates.parquet','inchikey14','monoisotopic_mass'),
    ):
        hits = []
        for batch in pq.ParquetFile(DATA/path).iter_batches(columns=[key,mz],batch_size=50000):
            frame = batch.to_pandas()
            frame[key] = frame[key].str[:14]
            hits.extend(selected(frame, frame[key], mz))
        record(name, hits)
    record('PubChemTier', tier_matches(DATA/'broad_pubchem', targets))
    ranks = pd.read_parquet(PANEL/'confirmed_ranks.parquet')
    if set(results.index) != set(ranks.index):
        raise ValueError('Blind predictions do not cover all external structures')
    candidates = pd.read_parquet(PANEL/'catalogue_features.parquet',columns=['molecule_id','inchikey14'])
    results['baseline_pool'] = results.index.isin({m for m,k in zip(candidates.molecule_id,candidates.inchikey14)
                                                    if m in targets.get(k, ())}) | ranks.baseline.gt(0)
    results['expanded_pool'] = results[['baseline_pool','ChEMBL','PubChemTier']].any(axis=1)
    results['expanded_only'] = results.expanded_pool & ~results.baseline_pool
    results['pubchem_only'] = results.PubChemTier & ~results.baseline_pool & ~results.ChEMBL
    results['baseline_top25'] = ranks.baseline.gt(0)
    columns = list(results)
    results = results.join(truth.stratum)
    report = {}
    for name, frame in [('all',results), *results.groupby('stratum')]:
        report[name] = {'n':len(frame), **{c:int(frame[c].sum()) for c in columns}}
    results.to_parquet(PANEL/'catalogue_membership.parquet')
    (PANEL/'catalogue_coverage.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
