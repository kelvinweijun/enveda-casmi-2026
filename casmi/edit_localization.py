"""Break isomer ties by matching fragment shifts to the atoms retained in reference fragments."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .analogue_neighborhood import reference_rows
from .chemistry import ATOM_MASSES, PROTON, neutral_mass
from .fragment_evidence import _fragment_costs
from .spectral_edits import PATTERNS


@lru_cache(maxsize=2048)
def fragment_atoms(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if (mol is None or mol.GetNumAtoms() > 62 or mol.GetNumBonds() > 56 or Chem.GetFormalCharge(mol)
            or any(a.GetIsotope() or a.GetSymbol() not in ATOM_MASSES for a in mol.GetAtoms())):
        return None
    h = ATOM_MASSES['H']
    atoms = np.array([ATOM_MASSES[a.GetSymbol()] + a.GetTotalNumHs() * h for a in mol.GetAtoms()])
    rows = []
    for mask, (cost, _) in _fragment_costs(mol).items():
        mass = sum(atoms[i] for i in range(len(atoms)) if mask & (1 << i))
        for shift in (-2, -1, 0, 1, 2):
            if mass + shift * h > 30:
                rows.append((mass + shift * h, np.exp(-.55 * cost - .35 * abs(shift)), mask))
    if not rows:
        return None
    rows.sort(key=lambda x:x[0])
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows], np.uint64)


@lru_cache(maxsize=6000)
def possible_sites(parent, method):
    mol = Chem.MolFromSmiles(parent)
    if mol is None:
        return {}
    name, delta, reaction = PATTERNS[method]
    if name in ('carbonyl_reduction', 'alkene_reduction') or delta <= 0:
        return {}
    expected = rdMolDescriptors.CalcExactMolWt(mol) + delta
    results = defaultdict(set)
    for (product,) in reaction.RunReactants((mol,)):
        mapped = [a for a in product.GetAtoms() if a.HasProp('old_mapno') and a.GetIntProp('old_mapno') == 1]
        if len(mapped) != 1:
            continue
        try:
            Chem.SanitizeMol(product)
            if abs(rdMolDescriptors.CalcExactMolWt(product) - expected) < .001:
                results[Chem.MolToSmiles(product, isomericSmiles=False)].add(mapped[0].GetIntProp('react_atom_idx'))
        except (RuntimeError, ValueError):
            continue
    return dict(results)


def peaks(row):
    mz = np.asarray(row.ms2_mzs, float)
    strength = np.asarray(row.ms2_normalized_intensities, float)
    ok = np.isfinite(mz) & np.isfinite(strength) & (strength > 0) & (mz > 25) & (mz < row.precursor_mz - 1.5)
    mz, strength = mz[ok], strength[ok]
    if not len(mz):
        return mz, strength
    keep = np.flatnonzero(strength >= .005 * strength.max())
    keep = keep[np.argsort(strength[keep], kind='stable')[-64:]]
    keep = keep[np.argsort(mz[keep])]
    return mz[keep], np.sqrt(strength[keep] / strength.max())


def localize(parent, positions, delta, query, reference):
    info = fragment_atoms(parent)
    if info is None:
        return None
    fm, prior, masks = info
    rm, ri = peaks(reference)
    qm, qi = peaks(query)
    sites = np.array(sorted(set.union(*positions.values())), dtype=np.uint64)
    bits = np.left_shift(np.uint64(1), sites)
    acc = np.zeros(len(sites))
    scale, informative = .15, 0
    adduct = PROTON if query.adduct == '[M+H]+' else -PROTON
    for mass, intensity in zip(rm, ri):
        tol = max(.012, mass * 18e-6)
        left, right = np.searchsorted(fm, [mass - adduct - tol, mass - adduct + tol])
        if right == left:
            continue
        weights = prior[left:right]
        inside = ((masks[left:right, None] & bits) != 0).T @ weights / weights.sum()
        if np.ptp(inside) < .2:
            continue
        levels = []
        for probe in (mass, mass + delta):
            a, b = np.searchsorted(qm, [probe - tol, probe + tol])
            levels.append(qi[a:b].max() if b > a else 0.)
        if max(levels) == 0:
            continue
        informative += 1
        acc += intensity * (levels[1] - levels[0]) * (inside - inside.mean())
        scale += intensity * max(levels)
    if informative < 2:
        return None
    return {s: float(acc[np.isin(sites, list(allowed))].mean() / scale) for s, allowed in positions.items()}


def extract_references(train, selection):
    spectra = {}
    pointer = 0
    positions = np.sort(selection.index)
    cols = ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    for batch in pq.ParquetFile(train).iter_batches(batch_size=8192, columns=cols, use_threads=False):
        lo, hi = np.searchsorted(positions, [pointer, pointer + len(batch)])
        if lo != hi:
            ids = positions[lo:hi]
            selected = batch.take(ids - pointer).to_pandas()
            for idx, row in zip(ids, selected.itertuples(index=False)):
                spectra[idx] = row
        pointer += len(batch)
    return spectra


def rerank(train, catalog, query, hits, proposals, blocked):
    q = query.set_index('spectrum_id', drop=False)
    refinfo = catalog.drop_duplicates('identity_group').set_index('identity_group')
    mass = pd.Series(neutral_mass(q.precursor_mz.to_numpy(), q.adduct.to_numpy()), index=q.index).groupby(q.molecule_id).median()
    scans = hits.loc[hits.spectrum_id.map(q.adduct).isin(['[M+H]+', '[M-H]-'])].copy()
    scans['adduct'] = scans.spectrum_id.map(q.adduct)
    scans = scans.sort_values('similarity', ascending=False).groupby(['molecule_id', 'reference']).head(2)
    bank = reference_rows(train, catalog, blocked, ['[M+H]+', '[M-H]-'])
    bank = bank.loc[bank.identity_group.isin(scans.reference)]
    ids = {(r.identity_group, r.adduct): r.Index for r in bank.itertuples()}
    spectra = extract_references(train, bank)
    scores = defaultdict(list)
    for rec in scans.itertuples(index=False):
        group, mid = rec.reference, rec.molecule_id
        parent = refinfo.smiles.at[group]
        d = mass[mid] - refinfo.mono_mass.at[group]
        for i, (_, delta, _) in enumerate(PATTERNS):
            if delta <= 0 or abs(delta - d) > max(.004, 12e-6 * mass[mid]):
                continue
            sites = possible_sites(parent, i)
            if len(sites) < 2:
                continue
            local = localize(parent, sites, delta, q.loc[rec.spectrum_id], spectra[ids[group, rec.adduct]])
            if local:
                for s, value in local.items():
                    scores[mid, s].append((rec.similarity, value))
    new = proposals.copy()
    new['site_score'] = [np.average([x[1] for x in v], weights=[x[0] for x in v]) if v else 0.
                         for v in (scores.get((m, s)) for m, s in zip(new.molecule_id, new.smiles))]
    return new.sort_values(['molecule_id', 'score', 'site_score', 'smiles'], ascending=[True, False, False, True])
