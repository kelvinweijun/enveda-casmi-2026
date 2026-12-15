"""Fit adduct-specific forward models of measured fragment and neutral-loss intensities."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy import linalg, sparse

from .analogue_neighborhood import BLOCK, encode_spectra, index_spectra, normalize, reference_rows

ADDUCTS = {'pos': '[M+H]+', 'neg': '[M-H]-'}
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
PATHS = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=1024)


@lru_cache(maxsize=180000)
def molecular_bits(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return (), ''
    env = tuple(MORGAN.GetFingerprint(mol).GetOnBits())
    path = tuple(1024 + b for b in PATHS.GetFingerprint(mol).GetOnBits())
    return env + path, rdMolDescriptors.CalcMolFormula(mol)


def design(smiles):
    coords, ptr = [], [0]
    for s in smiles:
        coords.extend(molecular_bits(s)[0])
        ptr.append(len(coords))
    return sparse.csr_matrix((np.ones(len(coords), np.float32), np.asarray(coords, np.int32),
                              np.asarray(ptr, np.int32)), shape=(len(ptr) - 1, 2048))


def solve(gram, cross, device):
    if device == 'cuda':
        import torch
        g, c = (torch.as_tensor(x, dtype=torch.float64, device='cuda') for x in (gram, cross))
        return torch.cholesky_solve(c, torch.linalg.cholesky(g)).float().cpu().numpy()
    return linalg.solve(gram, cross, assume_a='pos', check_finite=False).astype(np.float32)


def train_models(train, mapping, blocked, out, device='cpu'):
    out = Path(out)
    selected = reference_rows(train, mapping, blocked, ADDUCTS.values())
    if set(selected.identity_group) & set(blocked):
        raise RuntimeError('An evaluation molecule entered forward model training')
    bank = index_spectra(train, selected)
    names = mapping.drop_duplicates('identity_group').set_index('identity_group').smiles
    structures = selected.identity_group.map(names)
    receipt = {}
    for mode, adduct in ADDUCTS.items():
        ix = np.flatnonzero(selected.adduct.eq(adduct).to_numpy())
        bx = bank[ix]
        df = np.bincount(bx.indices, minlength=bank.shape[1])
        bins = []
        for start in (0, 2 * BLOCK):
            eligible = np.flatnonzero(df[start:start + BLOCK] >= 8) + start
            # Handle the two axes independently so that common neutral losses cannot crowd out the ions.
            bins.extend(eligible[np.argsort(-df[eligible], kind='stable')[:1536]])
        bins = np.sort(np.asarray(bins))
        idf = np.sqrt(np.clip(np.log((len(ix) + 1) / (df[bins] + 1)), 1., 8.)).astype(np.float32)
        y = normalize(bx[:, bins], idf)
        x = design(structures.iloc[ix])
        valid = (x.getnnz(axis=1) > 0) & (y.getnnz(axis=1) > 0)
        x, y = x[valid], y[valid]
        n = x.shape[0]
        if n < 100:
            raise ValueError(f'Insufficient {adduct} references')
        xm = np.asarray(x.sum(axis=0), np.float64).ravel() / n
        ym = np.asarray(y.sum(axis=0, dtype=np.float64)).ravel() / n
        gram = (x.T @ x).toarray().astype(np.float64) - n * np.outer(xm, xm)
        cross = (x.T @ y).toarray().astype(np.float64) - n * np.outer(xm, ym)
        penalty = 35. + .003 * np.diag(gram)
        gram.flat[::len(gram) + 1] += penalty
        coef = solve(gram, cross, device)
        bias = ym - xm @ coef
        np.savez_compressed(out / f'forward_{mode}.npz', bins=bins.astype(np.int32), idf=idf,
                            coef=coef.astype(np.float16), bias=bias.astype(np.float32))
        receipt[mode] = dict(references=n, output_bins=len(bins), training_device=device)
        print(mode, receipt[mode], flush=True)
    return receipt


def diagnostic_projection(predicted):
    """Downweight fragment bins that most mass-compatible structures explain."""
    background = np.mean(np.square(predicted), axis=0)
    centered = (predicted - predicted.mean(axis=0)) / np.sqrt(background + 1. / predicted.shape[1])
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)


def score_model(candidates, query, out, with_control=True, *, diagnostic=False):
    query = query.reset_index(drop=True)
    spec = encode_spectra(query[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                          .itertuples(index=False, name=None))
    mids = query.molecule_id.to_numpy()
    masses = query.precursor_mz.to_numpy()
    rows = []
    features = 5 if diagnostic else 3
    totals = {m: np.zeros((len(vals), features), np.float64) for m, vals in candidates.items()}
    for mode, adduct in ADDUCTS.items():
        qix = np.flatnonzero(query.adduct.eq(adduct).to_numpy())
        if not len(qix):
            continue
        with np.load(Path(out) / f'forward_{mode}.npz', allow_pickle=False) as artifact:
            bins, idf = artifact['bins'], artifact['idf']
            coef, bias = artifact['coef'].astype(np.float32), artifact['bias']
        y = normalize(spec[qix][:, bins], idf)
        sizes = y.getnnz(axis=1)
        for mid, indices in pd.Series(mids[qix]).groupby(pd.Series(mids[qix]), sort=False).indices.items():
            if mid not in candidates:
                continue
            subset = np.asarray(indices)
            subset = subset[sizes[subset] >= 3]
            if not len(subset):
                continue
            p = np.maximum(design(candidates[mid]) @ coef + bias, 0.)
            p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
            # Select nearest-precursor scans of a different molecule as a spectrum-free negative control.
            totals[mid][:, 0] += (y[subset] @ p.T).mean(axis=0)
            if diagnostic:
                contrast = diagnostic_projection(p)
                totals[mid][:, 3] += (y[subset] @ contrast.T).mean(axis=0)
            if with_control:
                other = np.flatnonzero((mids[qix] != mid) & (sizes >= 3))
                if not len(other):
                    raise ValueError('Paired spectrum control requires at least two query identities per adduct')
                control = [other[np.argmin(np.abs(masses[qix[other]] - masses[qix[s]]))] for s in subset]
                totals[mid][:, 1] += (y[control] @ p.T).mean(axis=0)
                if diagnostic:
                    totals[mid][:, 4] += (y[control] @ contrast.T).mean(axis=0)
            totals[mid][:, 2] += 1
    columns = ['molecule_id', 'rank', 'smiles', 'formula', 'eligible', 'adducts_scored', 'analogue', 'control']
    if diagnostic:
        columns += ['diagnostic', 'diagnostic_control']
    for mid, values in candidates.items():
        for rank, (s, evidence) in enumerate(zip(values, totals[mid]), 1):
            real, control, count = evidence[:3]
            scale = max(1., count)
            scores = (real / scale, control / scale)
            if diagnostic:
                scores += tuple(evidence[3:] / scale)
            rows.append((mid, rank, s, molecular_bits(s)[1], bool(count), int(count), *scores))
    return pd.DataFrame(rows, columns=columns)
