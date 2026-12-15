"""Estimate acquisition-specific precursor error from other molecules with consistent formula predictions."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from .chemistry import PROTON

SHIFT = {'[M+H]+': PROTON, '[M-H]-': -PROTON}


@lru_cache(maxsize=30000)
def candidate_mass(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return np.nan
    return CalcExactMolWt(mol)


def measurements(query):
    ions = query.loc[query.adduct.isin(SHIFT), ['molecule_id', 'instrument_type', 'adduct', 'precursor_mz']].copy()
    ions['instrument_type'] = ions.instrument_type.fillna('unknown').str.strip().str.lower()
    ions = ions.loc[np.isfinite(ions.precursor_mz) & ions.precursor_mz.gt(0)]
    return ions.groupby(['molecule_id', 'instrument_type', 'adduct'], as_index=False).precursor_mz.median()


def fit_calibration(query, anchors):
    scans = measurements(query)
    reference = {}
    for mid, order in anchors.items():
        if len(order) < 3:
            continue
        masses = np.array([candidate_mass(s) for s in order[:3]])
        if np.isfinite(masses).all() and np.ptp(masses) < .0001:
            reference[mid] = float(masses[0])
    theoretical = scans.molecule_id.map(reference) + scans.adduct.map(SHIFT)
    scans['reference_ppm'] = (scans.precursor_mz / theoretical - 1.) * 1.e6
    scans['offset'] = 0.
    scans['scale'] = np.nan
    scans['references'] = 0
    for _, cohort in scans.groupby(['instrument_type', 'adduct'], sort=False):
        usable = cohort.loc[cohort.reference_ppm.abs().le(12.)]
        for row in cohort.itertuples():
            other = usable.loc[usable.molecule_id.ne(row.molecule_id)]
            if len(other) < 12:
                continue
            nearest = np.argsort(np.abs(other.precursor_mz.to_numpy() - row.precursor_mz), kind='stable')[:60]
            errors = other.reference_ppm.to_numpy()[nearest]
            center = np.median(errors)
            scale = max(.8, 1.4826 * np.median(np.abs(errors - center)))
            # A wide or weakly centered distribution provides insufficient information for a batch correction.
            if scale > 4. or abs(center) < .4 * scale:
                continue
            scans.at[row.Index, 'offset'] = center * len(errors) / (len(errors) + 6.)
            scans.at[row.Index, 'scale'] = scale
            scans.at[row.Index, 'references'] = len(errors)
    return scans


def mass_evidence(masses, reports):
    """Return the within-molecule mass evidence with and without the inferred offset."""
    shifts = reports.adduct.map(SHIFT).to_numpy()
    with np.errstate(invalid='ignore', divide='ignore'):
        ppm = (reports.precursor_mz.to_numpy()[:, None] / (masses[None, :] + shifts[:, None]) - 1.) * 1.e6
    standard = reports.scale.to_numpy()[:, None]
    offset = reports.offset.to_numpy()[:, None]
    # Student-t(3) keeps one atypical acquisition from ruling out a correct structure.
    zero = -2. * np.log1p((ppm / standard) ** 2 / 3.)
    corrected = -2. * np.log1p(((ppm - offset) / standard) ** 2 / 3.)
    return zero, corrected


def calibrated_ranks(anchors, calibration):
    groups = {m: g for m, g in calibration.loc[calibration.references.gt(0)].groupby('molecule_id')}
    ranked = {k: dict(anchors) for k in ('raw', 'adjusted', 'offset_only', 'two_adducts')}
    for mid, order in anchors.items():
        reports = groups.get(mid)
        if reports is None or len(order) < 3:
            continue
        stop = min(12, len(order))
        masses = np.array([candidate_mass(s) for s in order[:stop]])
        valid = np.isfinite(masses)
        if not valid.all() or np.ptp(masses) < .0001:
            continue
        raw, adjusted = mass_evidence(masses, reports)
        position = -np.log(np.arange(1, stop + 1))
        for arm, values in [('raw', raw), ('adjusted', adjusted), ('offset_only', adjusted - raw)]:
            scores = position + .40 * values.mean(axis=0)
            indices = np.argsort(-scores[1:], kind='stable') + 1
            ranked[arm][mid] = [order[0], *[order[i] for i in indices], *order[stop:]]
        if reports.adduct.nunique() < 2:
            continue
        # Require both ion modes to favor a different elemental composition before changing rank one.
        diff = adjusted[:, :min(4, stop)] - adjusted[:, 0, None]
        winners = np.flatnonzero((diff > 2.5).all(axis=0))
        if len(winners):
            j = int(winners[0])
            ranked['two_adducts'][mid] = [order[j], *order[:j], *order[j + 1:]]
    return ranked
