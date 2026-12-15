"""Read and compact ranked guesses using the competition scorer's structure equivalence."""
from collections import Counter
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


TAUTOMERS = rdMolStandardize.TautomerEnumerator()


def guess_slots(cell):
    if not isinstance(cell,str):
        return []
    guesses = (token.strip() for token in cell.split(';'))
    return [guess for guess in guesses if guess]


@lru_cache(maxsize=100000)
def composition(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return tuple(sorted(Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() != 1).items()))


@lru_cache(maxsize=100000)
def connectivity(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(TAUTOMERS.Canonicalize(mol))
        return key[:14] or None
    except (RuntimeError, ValueError, TypeError):
        return None


def compact(guesses):
    """Eliminate repeated scorer identities and leave the first occurrence ahead of every later guess."""
    counts = Counter(composition(s) for s in guesses)
    visited = set()
    result = []
    for s in guesses:
        elements = composition(s)
        if elements is None:
            continue
        if counts[elements] > 1:
            key = connectivity(s)
            if not key or (elements, key) in visited:
                continue
            visited.add((elements, key))
        result.append(s)
    return result or list(guesses[:1])


def scored_rank(guesses, answer):
    """Keep the original positions, including duplicates and malformed nonempty guesses."""
    key = connectivity(answer)
    if not key:
        raise ValueError('Invalid solution structure')
    elements = composition(answer)
    trimmed = (guess.strip() for guess in guesses)
    for rank, candidate in enumerate((part for part in trimmed if part), 1):
        if composition(candidate) == elements and connectivity(candidate) == key:
            return rank
    return 0
