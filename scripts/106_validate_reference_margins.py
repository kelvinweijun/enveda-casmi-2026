"""Test reference confidence when true spectral matches are available and when they are removed."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.fingerprint_agreement import fuse,reference_margin_fusion,score_candidates
from casmi.scoring_identity import scored_rank

DATA = ROOT/'analog_research'
EXTERNAL = DATA/'external_structure_benchmark'
OUT = DATA/'reference_margin_replay'
catalog = import_module('86_validate_mass_catalog')


def paired(before,after):
    delta = (1/after.replace(0,np.inf)-1/before.replace(0,np.inf)).to_numpy()
    boot = np.random.default_rng(261204).choice(delta,size=(5000,len(delta)),replace=True)
    return dict(n=len(before),base_mrr=float((1/before.replace(0,np.inf)).mean()),
        mrr=float((1/after.replace(0,np.inf)).mean()),delta=delta.mean(),
        wins=int((delta>0).sum()),losses=int((delta<0).sum()),top1=int(after.eq(1).sum()),
        top25=int(after.gt(0).sum()),ci95=np.quantile(boot.mean(axis=1),[.025,.975]).tolist())


def panels():
    directory = DATA/'catalogue_engine_replay'
    global_truth = pd.read_parquet(directory/'confirmed.parquet')
    all_features = pd.read_parquet(directory/'catalogue_features.parquet')
    for name,_,query,_ in catalog.panels():
        truth = global_truth.loc[global_truth.panel.eq(name)].copy()
        truth.index = truth.index.str.split('/',n=1).str[1]
        features = all_features.loc[all_features.molecule_id.str.startswith(name+'/')].copy()
        features['molecule_id'] = features.molecule_id.str.split('/',n=1).str[1]
        projections = score_candidates(features,query,DATA/'public_dec3/e112_code/model.pt',with_control=True)
        yield name,truth.answer,truth['rank'],features,projections
    yield ('external',pd.read_parquet(EXTERNAL/'truth.parquet').normalized_smiles,
           pd.read_parquet(EXTERNAL/'confirmed_ranks.parquet').baseline,
           pd.read_parquet(EXTERNAL/'catalogue_features.parquet'),pd.read_parquet(EXTERNAL/'fingerprint_scores.parquet'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report = {}
    for name,truth,baseline,features,projections in panels():
        if set(truth.index)!=set(features.molecule_id):
            raise ValueError(f'Incomplete candidate features for {name}')
        grids = {'protected':fuse(features,projections),
                 'reference_margin':reference_margin_fusion(features,projections),
                 'matched_substitute':reference_margin_fusion(features,projections,'agreement_control')}
        table = pd.DataFrame({'baseline':baseline})
        report[name] = {}
        for arm,ranks in grids.items():
            if set(ranks)!=set(truth.index):
                raise ValueError(f'Incomplete {arm} ranks')
            table[arm] = pd.Series({m:scored_rank(ranks[m],s) for m,s in truth.items()})
            report[name][arm] = paired(table.baseline,table[arm])
        report[name]['margin_vs_protected'] = paired(table.protected,table.reference_margin)
        table.to_parquet(OUT/(name+'_ranks.parquet'))
        print(name,{k:(round(v['delta'],5),v['wins'],v['losses']) for k,v in report[name].items()},flush=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
