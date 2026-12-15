"""Generate N-linked ribofuranosides from aglycones supported by a measured sugar loss."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

from .chemistry import PROTON

SUGARS = {'ribose': ('C1OC(CO)C(O)C1O', 132.042258736),
          'deoxyribose': ('C1OC(CO)C(O)C1', 116.047344116),
          'methylribose': ('C1OC(CO)C(O)C1OC', 146.0579088)}
TAUTOMER = rdMolStandardize.TautomerEnumerator()
TAUTOMER.SetMaxTautomers(24)
TAUTOMER.SetMaxTransforms(120)


@lru_cache(maxsize=12000)
def attach(base, sugar):
    molecule = Chem.MolFromSmiles(base)
    if molecule is None or Chem.GetFormalCharge(molecule) != 0:
        return ()
    ring_n = [a for a in molecule.GetAtoms() if a.GetAtomicNum() == 7 and a.IsInRing()]
    if not ring_n or molecule.GetNumHeavyAtoms() > 32:
        return ()
    ring = Chem.MolFromSmiles(SUGARS[sugar][0])
    expected = CalcExactMolWt(molecule) + SUGARS[sugar][1]
    guesses = set()
    for form in TAUTOMER.Enumerate(molecule):
        for atom in form.GetAtoms():
            if atom.GetAtomicNum() != 7 or not atom.IsInRing() or atom.GetFormalCharge() or atom.GetTotalNumHs() != 1:
                continue
            out = Chem.RWMol(Chem.CombineMols(form, ring))
            site = out.GetAtomWithIdx(atom.GetIdx())
            site.SetNumExplicitHs(0)
            site.SetNoImplicit(True)
            out.AddBond(atom.GetIdx(), form.GetNumAtoms(), Chem.BondType.SINGLE)
            if Chem.SanitizeMol(out, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                continue
            if abs(CalcExactMolWt(out) - expected) < .0001:
                guesses.add(Chem.MolToSmiles(out, isomericSmiles=False))
    return tuple(sorted(guesses))


def observed_losses(query, *, decoy_shift=0.):
    hits = []
    for row in query.itertuples(index=False):
        if row.adduct not in ('[M+H]+', '[M-H]-'):
            continue
        mz = np.asarray(row.ms2_mzs, dtype=float)
        intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
        keep = np.isfinite(mz) & np.isfinite(intensity) & (mz < row.precursor_mz - 1.) & (intensity > 0.)
        mz, intensity = mz[keep], intensity[keep]
        if len(mz) < 2:
            continue
        sign = PROTON if row.adduct == '[M+H]+' else -PROTON
        for name, (_, loss) in SUGARS.items():
            target = row.precursor_mz - loss + decoy_shift
            chosen = np.flatnonzero(np.abs(mz - target) <= max(.003, 12.e-6 * row.precursor_mz))
            if len(chosen):
                index = chosen[np.argmax(intensity[chosen])]
                strength = intensity[index] / intensity.max()
                if strength >= .12:
                    # Subtract the decoy offset for the control so its allowed structures stay mass-matched.
                    mass = mz[index] - sign - decoy_shift
                    hits.append((row.molecule_id, name, mass, strength, row.spectrum_id))
    return hits


def proposals(hits, library):
    """The library has one row per curated identity and is sorted by exact mass."""
    records = {}
    masses = library.mono_mass.to_numpy()
    for mid, sugar, base_mass, strength, scan in hits:
        tol = max(.0025, 8.e-6 * base_mass)
        lo, hi = np.searchsorted(masses, [base_mass - tol, base_mass + tol])
        for base in library.iloc[lo:hi].itertuples(index=False):
            for smi in attach(base.smiles, sugar):
                key = mid, smi
                weight = strength / (1. + ((base_mass - base.mono_mass) / tol) ** 2)
                if key not in records:
                    records[key] = [weight, {scan}, sugar, base.smiles]
                else:
                    records[key][0] = max(records[key][0], weight)
                    records[key][1].add(scan)
    return records
