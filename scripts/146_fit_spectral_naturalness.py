"""Predict an independent structural prior from spectra with formula-held-out calibration."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger, RDPaths
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.analogue_neighborhood import index_spectra
from casmi.natural_product_evidence import describe, fit
from casmi.structural_properties import ADDUCT

DATA = ROOT/'analog_research'
OUT = DATA/'spectral_naturalness'
previous = import_module('128_fit_structural_properties')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows = pd.read_parquet(DATA/'structural_properties/fit_rows.parquet').sort_index()
    ids = pd.read_parquet(previous.IDS,columns=['inchikey14','scorer_key','identity_group'])
    keys = import_module('114_fit_diagnostic_fingerprints').holdout()
    excluded = set(ids.loc[ids.inchikey14.isin(keys)|ids.scorer_key.isin(keys),'identity_group'])
    if set(rows.identity_group)&excluded:
        raise ValueError('An evaluation identity is present in model training')
    rows = rows.loc[[describe(s) is not None for s in rows.smiles]].copy()
    bank = index_spectra(previous.TRAIN,rows)
    path = Path(RDPaths.RDContribDir)/'NP_Score/publicnp.model.gz'
    report = dict(source='https://github.com/rdkit/rdkit/tree/master/Contrib/NP_Score',
                  fragment_model_sha256=sha256(path.read_bytes()).hexdigest(),
                  excluded_identity_groups=len(excluded),spectra=len(rows),models={})
    for mode,adduct in ADDUCT.items():
        mask = rows.adduct.eq(adduct).to_numpy()
        meta = rows.loc[mask]
        descriptions = [describe(s) for s in meta.smiles]
        folds = np.asarray([int.from_bytes(sha256(x[2].encode()).digest()[:4],'big')%10 for x in descriptions])
        model,stats = fit(bank[mask],np.stack([x[0] for x in descriptions]),np.array([x[1] for x in descriptions]),
                          meta.source.to_numpy(),folds)
        np.savez_compressed(OUT/(mode+'.npz'),**model)
        report['models'][mode] = dict(train=int((folds>=2).sum()),held_formulas=len({x[2] for x,i in
                                      zip(descriptions,folds) if i==0}),metrics=stats)
        print(mode,stats,flush=True)
    (OUT/'fit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
