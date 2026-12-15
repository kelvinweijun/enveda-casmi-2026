"""MetFrag-lite: how much of the measured spectrum can a candidate explain?

Break one or two single bonds of the candidate, form the fragment neutral
masses, turn them into ion series (H shifts and a proton) and measure the
fraction of sqrt-intensity that lands on an observed peak.

This is the channel the discussion thread singles out as the one that
*separates same-formula isomers* - i.e. the evidence that actually reorders a
list once the right structure is already in it.  Applied to every molecule it
dilutes the forward models (0.399 -> 0.390 in a public ablation), so the meta
uses it as a tie-breaker and for the molecules the forward models cannot score.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chemistry import ATOM_MASSES, PROTON
from .config import Config
from .spectrum import clean

H_ATOM = ATOM_MASSES["H"]

_FRAG_POOL = None


def _frag_pool(workers: int):
    """One worker pool per process: spawning four RDKit processes per molecule
    (Windows spawn) costs more than the fragmentation itself."""
    global _FRAG_POOL
    if _FRAG_POOL is None:
        import atexit
        from multiprocessing import Pool

        _FRAG_POOL = Pool(workers)
        atexit.register(_FRAG_POOL.terminate)
    return _FRAG_POOL


def mol_graph(smiles: str):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    weights = np.zeros(n, dtype=np.float64)
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ATOM_MASSES:
            return None
        weights[atom.GetIdx()] = ATOM_MASSES[symbol] + atom.GetTotalNumHs() * H_ATOM
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return weights, bonds, n


def _components(n: int, bonds: Sequence[Tuple[int, int]], dropped) -> List[List[int]]:
    adjacency: List[List[int]] = [[] for _ in range(n)]
    for i, (a, b) in enumerate(bonds):
        if i in dropped:
            continue
        adjacency[a].append(b)
        adjacency[b].append(a)
    seen = np.zeros(n, dtype=bool)
    components: List[List[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        current = [start]
        while stack:
            u = stack.pop()
            for v in adjacency[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
                    current.append(v)
        components.append(current)
    return components


def fragment_masses(smiles: str, max_breaks: int = 2, max_bonds: int = 34) -> np.ndarray:
    graph = mol_graph(smiles)
    if graph is None:
        return np.zeros(0, dtype=np.float64)
    weights, bonds, n = graph
    nb = len(bonds)
    if nb == 0:
        return np.array([weights.sum()])
    if nb > max_bonds:
        return np.array([weights.sum()])
    out = {float(weights.sum())}
    for i in range(nb):
        for comp in _components(n, bonds, {i}):
            out.add(float(weights[comp].sum()))
    if max_breaks >= 2:
        for i in range(nb):
            for j in range(i + 1, nb):
                for comp in _components(n, bonds, {i, j}):
                    out.add(float(weights[comp].sum()))
    return np.array(sorted(out), dtype=np.float64)


def explain_score(fragment_mass: np.ndarray, peak_mz: np.ndarray, peak_int: np.ndarray,
                  mode: float = 1.0, tol: float = 0.01,
                  h_shifts: Tuple[int, ...] = (-2, -1, 0, 1, 2)) -> float:
    if fragment_mass.size == 0 or peak_mz.size == 0:
        return 0.0
    proton = PROTON if mode > 0 else -PROTON
    series = []
    for dh in h_shifts:
        series.append(fragment_mass + dh * H_ATOM + proton)
    ion = np.sort(np.concatenate(series))
    weight = np.sqrt(np.asarray(peak_int, dtype=np.float64))
    total = weight.sum()
    if total <= 0:
        return 0.0
    idx = np.searchsorted(ion, peak_mz)
    matched = np.zeros(peak_mz.size, dtype=bool)
    for offset in (-1, 0):
        k = np.clip(idx + offset, 0, ion.size - 1)
        matched |= np.abs(ion[k] - peak_mz) <= tol
    return float(weight[matched].sum() / total)


def _worker(args):
    smiles, max_breaks, max_bonds = args
    try:
        return fragment_masses(smiles, max_breaks, max_bonds)
    except Exception:
        return np.zeros(0, dtype=np.float64)


def frag_scores(candidate_smiles: Sequence[str],
                spectra: Sequence[Tuple[np.ndarray, np.ndarray]],
                ion_mode: float,
                cfg: Optional[Config] = None,
                peaks: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None) -> np.ndarray:
    """Best explainability over all of a molecule's spectra, per candidate."""
    from multiprocessing import Pool

    cfg = cfg or Config()
    fcfg = cfg.frag
    out = np.zeros(len(candidate_smiles), dtype=np.float32)
    if not candidate_smiles or not spectra:
        return out
    if peaks is None:
        peaks = []
        for mz, inten in spectra:
            m2, i2 = clean(np.asarray(mz, np.float32), np.asarray(inten, np.float32),
                           floor=cfg.library.int_floor, topk=cfg.library.max_peaks,
                           power=1.0, ent_weight=False)
            peaks.append((m2.astype(np.float64), i2.astype(np.float64)))

    args = [(s, fcfg.max_breaks, fcfg.max_bonds) for s in candidate_smiles]
    workers = max(1, min(fcfg.workers, len(args)))
    if workers > 1 and len(args) > 16:
        fragments = _frag_pool(workers).map(_worker, args, chunksize=8)
    else:
        fragments = [_worker(a) for a in args]

    tol = cfg.library.mz_tol
    for j, frag in enumerate(fragments):
        if frag.size == 0:
            continue
        best = 0.0
        for m2, i2 in peaks:
            score = explain_score(frag, m2, i2, mode=ion_mode, tol=tol, h_shifts=fcfg.h_shifts)
            if score > best:
                best = score
        out[j] = best
    return out
