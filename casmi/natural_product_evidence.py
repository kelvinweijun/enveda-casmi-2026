"""Estimate natural-product likeness from independent spectral measurements."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Contrib.NP_Score import npscorer
from scipy.linalg import solve

from .analogue_neighborhood import BLOCK, encode_spectra
from .structural_properties import ADDUCT, ELEMENTS, spectral_matrix


@lru_cache(maxsize=1)
def fragment_model():
    return npscorer.readNPModel()


@lru_cache(maxsize=100000)
def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms() or '.' in smiles or Chem.GetFormalCharge(mol):
        return None
    atoms = list(mol.GetAtoms())
    numbers = [a.GetAtomicNum() for a in atoms]
    counts = [numbers.count(n) for n in ELEMENTS]
    formula_features = [1., *counts, sum(a.GetTotalNumHs() for a in atoms),
                        np.sqrt(len(atoms)), np.log1p(counts[1]), np.log1p(counts[2])]
    value = npscorer.scoreMol(mol,fragment_model())
    return np.asarray(formula_features),float(value),CalcMolFormula(mol)


def fit(bank, formula, values, source, folds):
    train = folds >= 2
    f = formula[train]
    base = solve(f.T@f+.1*np.eye(f.shape[1]),f.T@values[train],assume_a='pos')
    residual = values - formula@base
    counts = np.bincount(bank[train].indices,minlength=4*BLOCK)
    selected = []
    for block in range(0,4*BLOCK,BLOCK):
        avail = np.flatnonzero(counts[block:block+BLOCK]>=12)+block
        selected.extend(avail[np.argsort(-counts[avail],kind='stable')[:384]])
    bins = np.sort(selected)
    matrix = spectral_matrix(bank,bins)
    design = matrix[train]
    gram = (design.T@design).toarray().astype(float)
    gram.flat[::len(gram)+1] += 6.
    coef = solve(gram, design.T@residual[train], assume_a='pos')
    predictions = np.asarray(matrix@coef)
    model = dict(bins=bins,coef=coef.astype(np.float32),formula_coef=base)
    report = {}
    for domain in ('native','library'):
        calibration = (folds==1) & (source==domain)
        features = np.column_stack([np.ones(calibration.sum()),predictions[calibration]])
        intercept,slope = np.linalg.lstsq(features,residual[calibration],rcond=None)[0]
        prior_mean = float(residual[calibration].mean())
        prior_sd = max(.05,float(residual[calibration].std()))
        conditional_sd = max(.05,float((residual[calibration]-intercept-slope*predictions[calibration]).std()))
        model[domain] = np.asarray([intercept,slope,prior_mean,prior_sd,conditional_sd])
        held = (folds==0) & (source==domain)
        truth = residual[held]
        error = truth-intercept-slope*predictions[held]
        null = truth-prior_mean
        log_ratio = .5*((null/prior_sd)**2-(error/conditional_sd)**2) + np.log(prior_sd/conditional_sd)
        report[domain] = dict(calibration=int(calibration.sum()),held=int(held.sum()),
                             prior_rmse=float(np.sqrt(np.mean(null**2))),
                             conditional_rmse=float(np.sqrt(np.mean(error**2))),
                             held_nats=float(log_ratio.mean()))
    return model,report


def predict(queries,models):
    predictions = {}
    for mode, adduct in ADDUCT.items():
        q = queries.loc[queries.adduct.eq(adduct)].reset_index(drop=True)
        if q.empty:
            continue
        model = models[mode]
        spectra = q[['ms2_mzs','ms2_normalized_intensities','precursor_mz']].itertuples(index=False,name=None)
        matrix = spectral_matrix(encode_spectra(spectra),model['bins'])
        q['prediction'] = matrix@model['coef']
        q['domain'] = np.where(q.instrument_type.str.contains('timstof',case=False,na=False),'native','library')
        q = q.loc[np.diff(matrix.indptr)>=3]
        for (mid,domain),value in q.groupby(['molecule_id','domain']).prediction.mean().items():
            predictions.setdefault(mid,[]).append((mode,domain,float(value)))
    return predictions


def evidence(smiles,views,models):
    values = [describe(s) for s in smiles]
    ok = np.asarray([v is not None for v in values])
    prior = np.zeros(len(values))
    conditional = np.zeros_like(prior)
    if not ok.any():
        return prior,conditional
    f = np.stack([v[0] for v in values if v is not None])
    np_score = np.array([v[1] for v in values if v is not None])
    prior[ok] = np.clip(np_score,-3.,3.)
    contributions = []
    for mode,domain,pred in views:
        mod = models[mode]
        intercept,slope,mu,sigma,error = mod[domain]
        residual = np_score-f@mod['formula_coef']
        ratio = .5*(((residual-mu)/sigma)**2-((residual-intercept-slope*pred)/error)**2)
        contributions.append(np.clip(ratio+np.log(sigma/error),-3.,3.))
    if contributions:
        conditional[ok] = np.mean(contributions,axis=0)
    return prior,conditional
