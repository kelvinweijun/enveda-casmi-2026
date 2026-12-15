"""Compare structural fingerprint evidence across plausible tautomers of the same candidate."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.special import logsumexp

from .fingerprint_agreement import structure_bits
from .pubchem_spectral_search import score_matrix

ENUMERATOR = rdMolStandardize.TautomerEnumerator()
ENUMERATOR.SetMaxTautomers(24)
ENUMERATOR.SetMaxTransforms(80)


@lru_cache(maxsize=20000)
def forms(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return (), ()
    Chem.RemoveStereochemistry(molecule)
    original = Chem.MolToSmiles(molecule)
    try:
        inventory = {Chem.MolToSmiles(m): ENUMERATOR.ScoreTautomer(m) for m in ENUMERATOR.Enumerate(molecule)}
    except (RuntimeError, ValueError):
        return (smiles,), (0.,)
    inventory[original] = ENUMERATOR.ScoreTautomer(molecule)
    top = max(inventory.values())
    accepted = sorted((s for s in inventory if inventory[s] >= top - 6), key=lambda s: (-inventory[s], s))[:4]
    if original not in accepted:
        accepted.append(original)
    return tuple(accepted), tuple(float(inventory[s] - top) / 3. for s in accepted)


def marginal_scores(smiles, spectra):
    groups = [forms(s) for s in smiles]
    scores = np.full(len(groups), -np.inf)
    flattened = [structure_bits(s) for candidates, _ in groups for s in candidates]
    if not flattened:
        return scores
    values = score_matrix(flattened, spectra)
    offset = 0
    for index, (candidates, weights) in enumerate(groups):
        if not candidates:
            continue
        end = offset + len(weights)
        # Normalizing by the total prior weight avoids rewarding molecules with many enumerated forms.
        # These are bounded scoring weights, not thermodynamic populations or energies.
        scores[index] = logsumexp(values[offset:end] + weights) - logsumexp(weights)
        offset = end
    return scores
