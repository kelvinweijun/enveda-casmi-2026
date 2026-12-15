"""Mass arithmetic, adducts and the metric's identity function.

The competition score compares *tautomer-canonical InChIKey first blocks*
(inchikey14, RDKit pinned to 2026.03.3).  Consequences worth repeating
everywhere in this repo:

* stereochemistry is free - never model it,
* tautomers are free - canonicalise before comparing,
* inchikey14 is the unit for de-duplication, evaluation and candidate sets.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# --- monoisotopic masses (Da) ------------------------------------------------
ATOM_MASSES: Dict[str, float] = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
    "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965,
    "Fe": 55.9349375, "D": 2.0141017778, "Ca": 39.96259086, "Mg": 23.985041699,
    "Hg": 201.970643, "Cu": 62.92959772, "Zn": 63.92914201, "Mn": 54.93804428,
    "Cd": 113.903358, "Sn": 119.902194, "Al": 26.98153863, "Li": 7.01600455,
}
ELECTRON = 0.00054857990
PROTON = ATOM_MASSES["H"] - ELECTRON
H2O = 2 * ATOM_MASSES["H"] + ATOM_MASSES["O"]
NH4 = ATOM_MASSES["N"] + 4 * ATOM_MASSES["H"]
FORMATE = ATOM_MASSES["C"] + 2 * ATOM_MASSES["H"] + 2 * ATOM_MASSES["O"]
ACETATE = 2 * ATOM_MASSES["C"] + 4 * ATOM_MASSES["H"] + 2 * ATOM_MASSES["O"]

# name -> (multiplier n, charge z, mass delta d) with M = (mz * z - d) / n
ADDUCTS: Dict[str, Tuple[int, int, float]] = {
    "[M+H]+": (1, 1, PROTON),
    "[M+NH4]+": (1, 1, NH4 - ELECTRON),
    "[M+Na]+": (1, 1, ATOM_MASSES["Na"] - ELECTRON),
    "[M+K]+": (1, 1, ATOM_MASSES["K"] - ELECTRON),
    "[M-H2O+H]+": (1, 1, PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+2H]2+": (1, 2, 2 * PROTON),
    "[M]+": (1, 1, -ELECTRON),
    "[M-H2O]+": (1, 1, -ELECTRON - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + ATOM_MASSES["C"] + 4 * ATOM_MASSES["H"] + ATOM_MASSES["O"]),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * ATOM_MASSES["C"] + 3 * ATOM_MASSES["H"] + ATOM_MASSES["N"]),
    "[M-H]-": (1, 1, -PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[M-2H2O-H]-": (1, 1, -PROTON - 2 * H2O),
    "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON),
    "[M+Cl]-": (1, 1, ATOM_MASSES["Cl"] + ELECTRON),
    "[M]-": (1, 1, ELECTRON),
    "[M-2H]-": (1, 2, -2 * PROTON),
    "[M+Na-2H]-": (1, 1, ATOM_MASSES["Na"] - 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, ATOM_MASSES["Na"] - ELECTRON),
    "[2M+NH4]+": (2, 1, NH4 - ELECTRON),
    "[2M+K]+": (2, 1, ATOM_MASSES["K"] - ELECTRON),
    "[2M-H]-": (2, 1, -PROTON),
    "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON),
    "[2M+Na-2H]-": (2, 1, ATOM_MASSES["Na"] - 2 * PROTON),
    "[3M+H]+": (3, 1, PROTON),
    "[3M-H]-": (3, 1, -PROTON),
}

# the ten adducts the hidden test file uses (data page)
TEST_ADDUCTS: List[str] = [
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
]


def neutral_mass(mz: np.ndarray, adduct: Sequence[str]) -> np.ndarray:
    """Neutral monoisotopic mass from a precursor m/z and its adduct label."""
    mz = np.asarray(mz, dtype=np.float64)
    out = np.full(mz.shape, np.nan, dtype=np.float64)
    adduct = np.asarray(adduct, dtype=object)
    for name, (n, z, delta) in ADDUCTS.items():
        mask = adduct == name
        if mask.any():
            out[mask] = (mz[mask] * z - delta) / n
    # unknown labels: assume [M+H]+ / [M-H]- from the sign of the m/z ordering
    if (~np.isfinite(out)).any():
        unknown = ~np.isfinite(out)
        assumed = np.where(_ionization_of(adduct[unknown]) > 0, PROTON, -PROTON)
        out[unknown] = (mz[unknown] - assumed)
    return out


def _ionization_of(adduct: np.ndarray) -> np.ndarray:
    out = np.ones(len(adduct), dtype=np.int64)
    for i, a in enumerate(adduct):
        if isinstance(a, str) and a.endswith("-"):
            out[i] = -1
    return out


def formula_mass(formula: str) -> float:
    """Neutral monoisotopic mass by arithmetic on the molecular formula.

    Immune to the 0.005 Da precursor precision in riken and to adduct mislabels
    in gnps (the trick used by the public notebooks).
    """
    import re

    if not isinstance(formula, str) or not formula:
        return float("nan")
    total = 0.0
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if not element:
            continue
        if element not in ATOM_MASSES:
            return float("nan")
        total += ATOM_MASSES[element] * (int(count) if count else 1)
    return total


def mz_window(target: float, ppm: float) -> Tuple[float, float]:
    return target * (1.0 - ppm / 1e6), target * (1.0 + ppm / 1e6)


# --- the metric's identity ----------------------------------------------------
_RDKIT_READY = False
_TE = None


def _rdkit():
    global _RDKIT_READY, _TE
    if _RDKIT_READY:
        return _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    _TE = rdMolStandardize.TautomerEnumerator()
    _RDKIT_READY = True
    return _TE


def metric_key(smiles: str) -> Optional[str]:
    """Tautomer-canonical InChIKey first block, or None when unparseable."""
    if not smiles:
        return None
    try:
        te = _rdkit()
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = te.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(mol)
        return inchikey[:14] if inchikey else None
    except Exception:
        return None


def metric_keys(smiles: Iterable[str]) -> List[Optional[str]]:
    return [metric_key(s) for s in smiles]


def metric_key_cached(smiles: str) -> Optional[str]:
    """``metric_key`` memoised on the SMILES string.

    Evaluation canonicalises every guess independently, but the guesses come
    from a fixed candidate pool, so the same strings recur thousands of times
    and each canonicalisation costs ~45 ms.
    """
    return _metric_key_cache(smiles)


@lru_cache(maxsize=1_000_000)
def _metric_key_cache(smiles: str) -> Optional[str]:
    return metric_key(smiles)


def standard_key(inchikey: str, smiles: Optional[str] = None) -> Optional[str]:
    """metric_key for a training row.

    RDKit cannot go from an InChIKey back to a molecule, so the SMILES is the
    only route to the tautomer-canonical key.  Without one we keep the plain
    first block (still the right unit for de-duplication).
    """
    if smiles:
        key = metric_key(smiles)
        if key:
            return key
    if not isinstance(inchikey, str) or len(inchikey) < 14:
        return None
    return inchikey[:14]


def canonical_smiles(smiles: str) -> Optional[str]:
    try:
        te = _rdkit()
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(te.Canonicalize(mol))
    except Exception:
        return None


def exact_mass(smiles: str) -> Optional[float]:
    try:
        from rdkit import Chem
        from rdkit.Chem.Descriptors import ExactMolWt

        mol = Chem.MolFromSmiles(smiles)
        return float(ExactMolWt(mol)) if mol is not None else None
    except Exception:
        return None
