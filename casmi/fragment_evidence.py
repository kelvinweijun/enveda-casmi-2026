"""Candidate-conditional evidence from observed tandem MS fragment ions."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem

from .chemistry import ATOM_MASSES, PROTON


FEATURES = (
    "coverage", "tight_coverage", "plausible_coverage", "distinctive_coverage",
    "high_mass_distinctive", "repeated_distinctive", "above_shifted_null",
)
PATHWAY_FEATURES = tuple(
    f"{energy}_{cuts}_{bond}_{hydrogen}"
    for energy in ("energy_low", "energy_high", "energy_unknown")
    for cuts in ("one_cut", "two_cuts")
    for bond in ("single", "multiple_or_aromatic")
    for hydrogen in ("unshifted", "shifted")
)
SUPPORTED_ADDUCTS = {"[M+H]+": PROTON, "[M-H]-": -PROTON}


def _components(adj):
    remaining = (1 << len(adj)) - 1
    while remaining:
        frontier = remaining & -remaining
        nodes = 0
        while frontier:
            node = frontier & -frontier
            frontier ^= node
            nodes |= node
            frontier |= adj[node.bit_length() - 1] & ~nodes
        yield nodes
        remaining &= ~nodes


def _fragment_costs(mol):
    """Assign each connected fragment the cheapest enumerated boundary cut."""
    n = mol.GetNumAtoms()
    adjacency = [0] * n
    bonds = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[a] |= 1 << b
        adjacency[b] |= 1 << a
        # Relative feature inputs, not asserted energies.
        hetero = any(mol.GetAtomWithIdx(i).GetAtomicNum() not in (6, 1) for i in (a, b))
        multiple = bond.GetIsAromatic() or bond.GetBondTypeAsDouble() > 1
        cost = (0.75 if hetero else 1.05) + (0.65 if multiple else 0.0)
        bonds.append((a, b, cost, multiple))
    entire = (1 << n) - 1
    costs = {}

    def toggle(a, b):
        adjacency[a] ^= 1 << b
        adjacency[b] ^= 1 << a

    def record(cost, category):
        for fragment in _components(adjacency):
            evidence = (cost, category)
            if fragment != entire and evidence < costs.get(fragment, (np.inf, 0)):
                costs[fragment] = evidence

    for i, (a, b, cost, multiple) in enumerate(bonds):
        toggle(a, b)
        record(cost, 2 * int(multiple))
        for j in range(i + 1, len(bonds)):
            c, d, cost2, multiple2 = bonds[j]
            toggle(c, d)
            record(cost + cost2, 4 + 2 * int(multiple or multiple2))
            toggle(c, d)
        toggle(a, b)
    return costs


@lru_cache(maxsize=4096)
def fragment_signature(smiles: str, include_pathways=False):
    """Return neutral fragment masses with penalties for cuts and H shifts."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1
            or mol.GetNumBonds() > 64 or Chem.GetFormalCharge(mol)):
        return None
    atoms = list(mol.GetAtoms())
    if any(atom.GetSymbol() not in ATOM_MASSES or atom.GetIsotope() for atom in atoms):
        return None
    hydrogen = ATOM_MASSES["H"]
    n_h = [atom.GetTotalNumHs() for atom in atoms]
    atomic_masses = [ATOM_MASSES[a.GetSymbol()] + n_h[i] * hydrogen for i, a in enumerate(atoms)]
    masses, penalties, categories = [], [], []
    for mask, (cost, category) in _fragment_costs(mol).items():
        mass, hydrogens = 0.0, 0
        while mask:
            bit = mask & -mask
            mask ^= bit
            i = bit.bit_length() - 1
            mass += atomic_masses[i]
            hydrogens += n_h[i]
        for displacement in (-2, -1, 0, 1, 2):
            if displacement + hydrogens >= 0 and mass + displacement * hydrogen > 30:
                masses.append(mass + displacement * hydrogen)
                penalties.append(cost + 0.35 * abs(displacement))
                if include_pathways:
                    categories.append(category + int(displacement != 0))
    if not masses:
        return None
    order = np.argsort(masses)
    signature = (np.asarray(masses)[order], np.asarray(penalties)[order])
    return (*signature, np.asarray(categories)[order]) if include_pathways else signature


def _matches(signature, peaks, tolerance, null_offset=0.0):
    if signature is None:
        return np.zeros(len(peaks), dtype=float)
    masses, costs = signature[:2]
    positions = peaks + null_offset
    left = masses.searchsorted(positions - tolerance)
    right = masses.searchsorted(positions + tolerance, side="right")
    return np.fromiter(
        (np.exp(-0.55 * costs[lo:hi].min()) if hi > lo else 0.0 for lo, hi in zip(left, right)),
        dtype=float, count=len(peaks),
    )


def _pathway_profile(signature, peaks, tolerance, weights):
    """Fraction of observed signal assigned to each best matching cut type."""
    if signature is None:
        return np.zeros(8)
    masses, costs, categories = signature
    left = masses.searchsorted(peaks - tolerance)
    right = masses.searchsorted(peaks + tolerance, side="right")
    out = np.zeros(8)
    for lo, hi, weight in zip(left, right, weights):
        if hi > lo:
            out[categories[lo + costs[lo:hi].argmin()]] += weight
    return out


def _energy_group(value):
    # Competition collision_energy_ev holds normalized energy. Treat ramped
    # or unparseable acquisition metadata as unknown.
    try:
        energy = float(value)
    except (TypeError, ValueError):
        return 2
    return int(energy > 35) if np.isfinite(energy) and energy > 0 else 2


def _peaks(row, max_peaks=64):
    mz = np.asarray(row.ms2_mzs, dtype=float)
    intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
    precursor = float(row.precursor_mz)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 35) & (mz < precursor - 2) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        return mz, intensity
    idx = np.argsort(-intensity, kind="stable")[:max_peaks]
    weights = np.sqrt(intensity[idx])
    return mz[idx], weights / weights.sum()


def score_candidates(smiles, spectra, include_pathways=False):
    """Return raw and contrastive evidence for each candidate without label access."""
    signatures = [fragment_signature(s, include_pathways) for s in smiles]
    valid = np.asarray([signature is not None for signature in signatures])
    by_mode = {}
    for row in spectra:
        if row.adduct not in SUPPORTED_ADDUCTS:
            continue
        mz, weights = _peaks(row)
        if not len(mz):
            continue
        energy = _energy_group(getattr(row, "collision_energy_ev", None))
        by_mode.setdefault(row.adduct, []).append((mz, weights, float(row.precursor_mz), energy))

    size = len(FEATURES) + len(PATHWAY_FEATURES) * include_pathways
    features = np.zeros((len(smiles), size), dtype=float)
    spectra_used = 0
    energy_counts = np.zeros(3)
    if valid.sum() < 2:
        return features, valid, spectra_used
    for adduct, scans in by_mode.items():
        shift = SUPPORTED_ADDUCTS[adduct]
        for scan_index, (mz, weights, precursor, energy) in enumerate(scans):
            neutral = mz - shift
            tol = np.maximum(0.003, mz * 15e-6)
            wide = np.asarray([_matches(sig, neutral, 0.01) for sig in signatures])
            plausible = np.asarray([_matches(sig, neutral, tol) for sig in signatures])
            supported = plausible > 0
            counts = supported.sum(axis=0)
            specificity = (valid.sum() - counts) / (valid.sum() - 1)
            # Agreement within an adduct avoids treating a polarity switch as
            # failure to replicate a real fragment.
            repeat = np.zeros(len(mz))
            for other_index, (other_mz, _, _, _) in enumerate(scans):
                if other_index != scan_index:
                    repeat += np.any(np.abs(mz[:, None] - other_mz) <= tol[:, None], axis=1)
            repeat /= max(1, len(scans) - 1)
            null = sum(
                (np.asarray([_matches(sig, neutral, tol, offset) for sig in signatures]) @ weights)
                for offset in (-0.173, 0.173)
            ) / 2
            features[:, :len(FEATURES)] += np.column_stack((
                (wide > 0) @ weights,
                supported @ weights,
                plausible @ weights,
                plausible @ (weights * specificity),
                plausible @ (weights * specificity * mz / precursor),
                plausible @ (weights * specificity * repeat),
                plausible @ weights - null,
            ))
            if include_pathways:
                start = len(FEATURES) + 8 * energy
                features[:, start:start + 8] += [_pathway_profile(s, neutral, tol, weights) for s in signatures]
                energy_counts[energy] += 1
            spectra_used += 1
    if spectra_used:
        features[:, :len(FEATURES)] /= spectra_used
        if include_pathways:
            features[:, len(FEATURES):] /= np.repeat(np.maximum(energy_counts, 1), 8)
    return features, valid, spectra_used
