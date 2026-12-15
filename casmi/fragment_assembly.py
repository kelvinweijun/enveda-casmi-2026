"""Retrieve mass-compatible structures by joining two library fragments."""
from collections import defaultdict

import numpy as np
from rdkit.Chem import BRICS

from .chemistry import ATOM_MASSES
from .edit_localization import peaks
from .fragment_evidence import SUPPORTED_ADDUCTS
from .fragment_swaps import rejoin
from .scoring_identity import composition, connectivity


class FragmentBank:
    def __init__(self, table):
        table = table.sort_values(['mass', 'tag', 'smiles']).reset_index(drop=True)
        self.mass = table.mass.to_numpy()
        self.smiles = table.smiles.to_numpy()
        self.tags = table.tag.to_numpy()
        self.prior = .018 * np.log2(np.minimum(100, table['count'].to_numpy()) + 1)
        self.groups = {tag: (table.mass.iloc[ix].to_numpy(), ix) for tag, ix in table.groupby('tag').indices.items()}
        partners = defaultdict(set)
        for group in BRICS.reactionDefs:
            for left, right, bond in group:
                if bond == '-':
                    partners[int(left)].add(int(right))
                    partners[int(right)].add(int(left))
        self.partners = {tag: sorted(x for x in values if x in self.groups) for tag, values in partners.items()}

    def spectrum_support(self, scans, target):
        support = np.zeros(len(self.mass))
        hydrogen = ATOM_MASSES['H']
        for scan in scans:
            if scan.adduct not in SUPPORTED_ADDUCTS:
                continue
            mz, abundance = peaks(scan)
            ordered = np.argsort(-abundance, kind='stable')[:32]
            for peak, value in zip(mz[ordered], abundance[ordered]):
                neutral = peak - SUPPORTED_ADDUCTS[scan.adduct]
                if not 24 < neutral < target - 24:
                    continue
                tolerance = max(.003, peak * 18e-6)
                for shift in (0, 1, -1, 2, -2):
                    expected = neutral - shift * hydrogen
                    left, right = np.searchsorted(self.mass, [expected - tolerance, expected + tolerance])
                    np.maximum(support[left:right], value / (1. + .4 * abs(shift)), out=support[left:right])
        return support

    def proposals(self, scans, target, limit=96, max_anchors=384, max_partners=12, elements=None):
        if not np.isfinite(target):
            return []
        tolerance = max(.004, target * 12e-6)
        support = self.spectrum_support(scans, target)
        priority = .75 * support + self.prior
        left = np.flatnonzero(support > .08)
        left_elements = {}
        if elements is not None:
            target_counts = dict(elements)
            for i in left:
                fragment = {atom: count for atom, count in composition(self.smiles[i]) if atom > 1}
                if all(count <= target_counts.get(atom, 0) for atom, count in fragment.items()):
                    remaining = tuple((atom, count - fragment.get(atom, 0)) for atom, count in elements
                                      if count > fragment.get(atom, 0))
                    left_elements[i] = remaining
            left = np.asarray(list(left_elements), dtype=np.int64)
        left = left[np.argsort(-priority[left], kind='stable')[:max_anchors]]
        pairs = {}
        for i in left:
            complement = target - self.mass[i]
            for tag in self.partners.get(self.tags[i], ()):
                weights, positions = self.groups[tag]
                lo, hi = np.searchsorted(weights, [complement - tolerance, complement + tolerance])
                candidates = positions[lo:hi]
                if elements is not None and len(candidates):
                    requested = left_elements[i]
                    compatible = [tuple((a, n) for a, n in composition(self.smiles[j]) if a > 1) == requested
                                  for j in candidates]
                    candidates = candidates[compatible]
                if not len(candidates):
                    continue
                score = (self.prior[i] + self.prior[candidates] + .45 * support[i]
                         + .55 * support[candidates] - .025 * np.abs(complement - self.mass[candidates]) / tolerance)
                for j in np.argsort(-score, kind='stable')[:max_partners]:
                    key = tuple(sorted((i, candidates[j])))
                    pairs[key] = max(float(score[j]), pairs.get(key, -np.inf))
        best = sorted(pairs, key=lambda key: (-pairs[key], key))[:max(512, 5 * limit)]
        products = []
        seen = set()
        for i, j in best:
            candidate, mass = rejoin(self.smiles[i], self.smiles[j])
            if not candidate or abs(mass - target) > tolerance:
                continue
            key = connectivity(candidate)
            if key and key not in seen:
                seen.add(key)
                products.append((candidate, pairs[i, j], int(support[i] > 0) + int(support[j] > 0)))
                if len(products) == limit:
                    break
        return products
