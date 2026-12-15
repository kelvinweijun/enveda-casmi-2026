"""Rank molecular structures using public annotations, experimental spectra and team models."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from .chemistry import ADDUCTS, formula_mass, neutral_mass
from .compact_spectral import score_model as compact_score
from .forward_spectrum import score_model as forward_score
from .reference_consensus import scan_library
from .scoring_identity import connectivity
from .spectral_edits import targeted_search, propose


def official_catalog(train):
    meta = pd.read_parquet(train, columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib'])
    meta = meta.dropna().drop_duplicates().rename(columns={'normalized_smiles': 'smiles', 'molecular_formula': 'formula'})
    counts = meta.groupby('inchikey14').ingest_lib.nunique()
    only_screen = set(meta.inchikey14) - set(meta.loc[meta.ingest_lib.ne('enveda-180'), 'inchikey14'])
    meta = meta.sort_values(['inchikey14','smiles'], kind='stable').drop_duplicates('inchikey14').reset_index(drop=True)
    meta['identity_group'] = np.arange(len(meta))
    meta['mono_mass'] = meta.formula.map({f: formula_mass(f) for f in meta.formula.unique()})
    meta['prior'] = .20 * np.log1p(meta.inchikey14.map(counts)) - .48 * meta.inchikey14.isin(only_screen)
    return meta[['smiles','mono_mass','identity_group','inchikey14','prior']]


def molecule_masses(query):
    q = query.loc[query.adduct.isin(ADDUCTS), ['molecule_id','adduct','precursor_mz']].copy()
    q['mass'] = neutral_mass(q.precursor_mz.to_numpy(), q.adduct.to_numpy())
    q = q.loc[np.isfinite(q.mass) & q.mass.gt(0)]
    centers = q.groupby(['molecule_id','adduct']).mass.median()
    result = {}
    for mid, ions in centers.groupby(level=0, sort=False):
        mass = ions.to_numpy()
        weight = np.where(ions.index.get_level_values('adduct').isin(['[M+H]+','[M-H]-']), 2., 1.)
        error = abs(mass[:, None] - mass[None, :])
        tolerance = np.maximum(.004, mass * 15e-6)
        support = error <= tolerance[:, None]
        best = np.argmax(support @ weight)
        result[mid] = float(np.average(mass[support[best]], weights=weight[support[best]]))
    for mid, scans in query.loc[~query.molecule_id.isin(result)].groupby('molecule_id', sort=False):
        mz = scans.precursor_mz.to_numpy(dtype=float)
        valid = np.isfinite(mz) & (mz > 0)
        if valid.any():
            polarity = scans.ionization_mode.eq('negative').to_numpy()
            result[mid] = float(np.median(mz[valid] + np.where(polarity[valid], 1.007276, -1.007276)))
    return result


def catalogue_candidates(masses, catalog):
    table = catalog.loc[np.isfinite(catalog.mass) & catalog.smiles.notna()].sort_values('mass', kind='stable')
    values = table.mass.to_numpy()
    parts = []
    for mid, mass in masses.items():
        tol = max(.004, mass * 15e-6)
        lo = np.searchsorted(values, mass - tol)
        hi = np.searchsorted(values, mass + tol, side='right')
        part = table.iloc[lo:hi].copy()
        if part.empty and len(table):
            # Even an unseen formula gets the closest catalogue candidates, behind any exact generated products.
            near = np.arange(max(0, lo-25), min(len(table), lo+25))
            part = table.iloc[near[np.argsort(abs(values[near]-mass), kind='stable')[:25]]].copy()
        part['error'] = abs(part.mass - mass) / tol
        parts.append(part.assign(molecule_id=mid))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*table,'molecule_id','error'])


@lru_cache(maxsize=180000)
def raw_key(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else ''


def natural_catalog(coconut, prior=None):
    co = pd.read_csv(coconut, usecols=['canonical_smiles','standard_inchi_key','exact_molecular_weight'])
    co = co.rename(columns={'canonical_smiles':'smiles','exact_molecular_weight':'mass'})
    co['inchikey14'] = co.pop('standard_inchi_key').str.slice(0,14)
    if prior is None:
        co['prior'] = .30
    else:
        with np.load(prior, allow_pickle=False) as data:
            import hashlib
            digest = hashlib.sha256(co.inchikey14.fillna('').str.cat(sep='\n').encode()).hexdigest()
            if digest != data['key_digest'].item() or len(data['documentation']) != len(co):
                raise ValueError('COCONUT structure inventory differs from the documentation vector')
            co['prior'] = .30 + data['documentation'].astype(float)/64.
    return co[['inchikey14','smiles','mass','prior']]


def named_catalogs(mapping, coconut, pubchemlite, prior=None):
    co = natural_catalog(coconut, prior)
    pc = pd.read_parquet(pubchemlite, columns=['smiles','exact_mass']).rename(columns={'exact_mass':'mass'})
    pc['inchikey14'] = ''
    pc['prior'] = .05
    official = mapping.rename(columns={'mono_mass':'mass'})
    cols = ['inchikey14','smiles','mass','prior']
    return pd.concat([co[cols], pc[cols], official[cols]], ignore_index=True)


def reference_strength(pairs):
    """Count independent adduct/energy conditions. Repeated library entries cast only one vote."""
    if pairs.empty:
        return pd.DataFrame(columns=['molecule_id','inchikey14','smiles','reference'])
    pairs = pairs.copy()
    cosine = pairs.cosine.where(pairs.cosine_peaks.ge(6), 0.)
    entropy = pairs.entropy.where(pairs.fragment_peaks.ge(4), 0.)
    pairs['quality'] = np.maximum(.91*cosine, .60*entropy+.40*cosine)
    pairs = pairs.sort_values('quality', ascending=False, kind='stable')
    pairs = pairs.drop_duplicates(['molecule_id','raw_key','condition'])
    grouped = pairs.groupby(['molecule_id','raw_key'], sort=False)
    top = grouped.head(1).copy()
    mean_two = grouped.head(2).groupby(['molecule_id','raw_key']).quality.mean()
    top = top.set_index(['molecule_id','raw_key'])
    extra = grouped.quality.size().sub(1).clip(0,2)
    top['reference'] = 11.*(top.quality - .59).clip(lower=0) + 3.*(mean_two-.69).clip(lower=0) + .26*extra
    return top.reset_index().rename(columns={'raw_key':'inchikey14'})[['molecule_id','inchikey14','smiles','reference']]


def build_features(query, candidates, pairs, products, models):
    idx = ['molecule_id','inchikey14']
    refs = reference_strength(pairs)
    refs['prior'] = 0.
    refs['error'] = 0.
    products = products.copy()
    products['inchikey14'] = products.smiles.map(raw_key)
    products['edit_evidence'] = products['score']
    products['prior'] = -.25
    products['error'] = 0.
    items = pd.concat([candidates, refs, products], ignore_index=True)
    missing = items.inchikey14.fillna('').eq('')
    items.loc[missing,'inchikey14'] = items.loc[missing,'smiles'].map(raw_key)
    items = items.loc[items.inchikey14.ne('')].sort_values('prior', ascending=False, kind='stable')
    rows = items.groupby(idx, sort=False).agg(smiles=('smiles','first'), prior=('prior','max'),
                                              error=('error','min'), reference=('reference','max'),
                                              edit_evidence=('edit_evidence','max')).fillna(0.).reset_index()
    by_molecule = rows.drop_duplicates(['molecule_id','smiles']).groupby('molecule_id', sort=False).smiles.agg(list).to_dict()
    for name, function, checkpoint in models:
        stats = function(by_molecule, query, checkpoint, with_control=False)
        scored = stats[['molecule_id','smiles','analogue','eligible']].copy()
        scored[name] = scored.analogue.where(scored.eligible)
        rows = rows.merge(scored[['molecule_id','smiles',name]], on=['molecule_id','smiles'],
                          how='left', validate='many_to_one')
    return rows


def scoring_order(features, residual=None):
    result = features.copy()
    structural = np.zeros(len(result))
    total = np.zeros(len(result))
    for name, weight in [('ridge', .45), ('forward', .25), ('direct', .30)]:
        if name not in result:
            continue
        group = result.groupby('molecule_id', sort=False)[name]
        spread = group.transform('std').fillna(0.)
        value = ((result[name] - group.transform('mean'))/spread.clip(lower=.045)).clip(-3, 3)
        usable = result[name].notna() & spread.gt(1e-8)
        structural += weight*value.where(usable, 0.)
        total += weight*usable
    result['evidence'] = (structural/np.maximum(total, 1e-8) + result.reference + .80*result.prior
                          + 2.8*result.edit_evidence - .50*result.error.clip(upper=10))
    if residual is not None:
        from .catalogue_calibration import adjustments
        result['evidence'] += adjustments(result,residual)
    return result.sort_values(['evidence','error','smiles'], ascending=[False,True,True], kind='stable')


def ordered_guesses(ordered):
    answers = {}
    for mid, items in ordered.groupby('molecule_id', sort=False):
        guesses, seen = [], set()
        for smi in items.smiles:
            key = connectivity(smi)
            if key and key not in seen:
                guesses.append(smi)
                seen.add(key)
                if len(guesses) == 25:
                    break
        answers[mid] = guesses
    return answers


def rank(features, residual=None):
    return ordered_guesses(scoring_order(features, residual))


def run(query, train, gnps, coconut, pubchemlite, weights, ridge, output, *, exclude_sources=(), blocked_keys=(),
        chembl=None, pubchem=None, broad_policy='protected', withheld_reference_identities=()):
    query = query.reset_index(drop=True).copy()
    query['molecule_id'] = query.molecule_id.astype(str)
    mapping = official_catalog(train)
    prior = Path(weights)/'documentation.npz'
    allowed = mapping.loc[~mapping.inchikey14.isin(blocked_keys)] if len(blocked_keys) else mapping
    inventory = named_catalogs(allowed, coconut, pubchemlite, prior if prior.exists() else None)
    matches = catalogue_candidates(molecule_masses(query), inventory)
    del inventory
    print('Mass-matched catalogue entries', len(matches), flush=True)
    clean_eval = bool(exclude_sources)
    skip_copies = clean_eval or bool(withheld_reference_identities)
    direct, _ = scan_library(train, query, exclude_sources=list(exclude_sources), exclude_copies=skip_copies)
    if len(blocked_keys):
        direct = direct.loc[~direct.raw_key.isin(blocked_keys)]
    extra, _ = scan_library(gnps, query, exclude_copies=skip_copies, source_label='GNPS CC0')
    pairs = pd.concat([direct, extra], ignore_index=True)
    if withheld_reference_identities:
        identities = {s: connectivity(s) for s in pairs.smiles.dropna().unique()}
        pairs = pairs.loc[~pairs.smiles.map(identities).isin(withheld_reference_identities)]
    print('Measured scan pairs', len(direct), len(extra), flush=True)
    blocked = mapping.loc[mapping.inchikey14.isin(blocked_keys), 'identity_group'].tolist()
    hits = targeted_search(train, mapping, query, blocked, energy_strata=True, include_screen=not clean_eval)
    products = propose(query, hits, mapping)
    products = products.groupby('molecule_id', sort=False).head(180)
    print('Mass-consistent analogue products', len(products), flush=True)
    models = [('forward',compact_score, Path(weights)/'compact_forward.npz'),
              ('direct',compact_score, Path(weights)/'compact_direct.npz')]
    if ridge is not None:
        models.append(('ridge',forward_score,ridge))
    fine = Path(weights)/'with_differences.npz'
    if fine.exists():
        from functools import partial
        from .fragment_differences import encode_spectra
        models.append(('fine',partial(compact_score,encoder=encode_spectra),fine))
    features = build_features(query, matches, pairs, products, models)
    counts = pd.read_parquet(Path(pubchemlite).with_name('pubchemlite_popularity.parquet')).set_index('key')
    prior = (.21*np.log1p(counts.pubmed_count.clip(0,3000)) + .03*np.log1p(counts.patent_count.clip(0,1000))
             + .09*np.log1p(counts.anno_type_count.clip(0,11)))
    features['literature'] = features.inchikey14.map(prior).fillna(0.)
    features['prior'] += features.literature
    if output is not None:
        features.to_parquet(Path(output)/'catalogue_features.parquet', index=False)
    if chembl is not None:
        from .broad_catalogue import additional_features, combined_rank, source_candidates
        candidates = source_candidates(query, chembl, pubchem)
        new = additional_features(query, candidates, features, models, prior)
        if output is not None:
            new.to_parquet(Path(output)/'broad_features.parquet', index=False)
        print('Scored additional structures', len(new), 'across', new.molecule_id.nunique(), 'molecules', flush=True)
        return combined_rank(features, new, broad_policy)
    calibration = Path(weights)/'catalogue_calibration.json'
    if calibration.exists():
        import json
        return rank(features,json.loads(calibration.read_text(encoding='utf8')))
    return rank(features)
