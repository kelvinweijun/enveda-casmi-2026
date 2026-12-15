"""Test one fixed fragment/fingerprint decision on the scored parent and an external panel."""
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
from casmi.fingerprint_agreement import condition_predictions
from casmi.isomer_disagreement import apply, comparisons, decisions
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT/'analog_research'
EXTERNAL = DATA/'external_structure_benchmark'
OUT = DATA/'isomer_disagreement'
catalog = import_module('86_validate_mass_catalog')


def panels():
    all_truth = pd.read_parquet(DATA/'catalogue_engine_replay/confirmed.parquet')
    for name,folder,query,anchor in catalog.panels():
        truth = all_truth.loc[all_truth.panel == name].copy()
        truth.index = truth.index.str.split('/',n=1).str[1]
        measured = pd.read_parquet(folder/'frozen_candidate_evidence.parquet')
        strong = measured.loc[measured.library_max.ge(.85)]
        strong = set(zip(strong.molecule_id, strong.metric_key))
        protect = {m for m, order in anchor.items() if (m,connectivity(order[0])) in strong}
        yield name,query,anchor,protect,truth.answer,truth.parent_rank
    truth = pd.read_parquet(EXTERNAL/'truth.parquet')
    query = pd.read_parquet(EXTERNAL/'queries.parquet')
    anchor = json.loads((EXTERNAL/'rankings.json').read_bytes())['baseline']
    measures = pd.read_parquet(EXTERNAL/'catalogue_features.parquet')
    strong = measures.loc[measures.reference.ge(1.2)]
    strong = set(zip(strong.molecule_id,strong.smiles))
    protect = {m for m,order in anchor.items() if (m,order[0]) in strong}
    yield 'external',query,anchor,protect,truth.normalized_smiles,pd.read_parquet(EXTERNAL/'confirmed_ranks.parquet').baseline


def grade(baseline, anchor, truth, changes):
    result = baseline.copy()
    reranked = apply(anchor,changes)
    for mid in changes:
        if scored_rank(anchor[mid],truth[mid]) != baseline.at[mid]:
            raise ValueError(f'Archived parent rank changed for {mid}')
        result.at[mid] = scored_rank(reranked[mid],truth[mid])
    before = 1/baseline.replace(0,np.inf)
    after = 1/result.replace(0,np.inf)
    delta = (after-before).to_numpy()
    rng = np.random.default_rng(261204)
    ci = np.quantile(rng.choice(delta,size=(5000,len(delta)),replace=True).mean(axis=1),[.025,.975])
    return dict(n=len(truth),changes=len(changes),wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                top1_before=int(baseline.eq(1).sum()),top1_after=int(result.eq(1).sum()),
                base_mrr=before.mean(),mrr=after.mean(),delta=delta.mean(),ci95=ci.tolist())


def main():
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model = DATA/'public_dec3/e112_code/model.pt'
    report = {}
    for name,query,anchor,protect,truth,baseline in panels():
        if set(query.molecule_id) != set(anchor) or set(truth.index) != set(anchor):
            raise ValueError(f'Panel {name} is incomplete')
        projections = condition_predictions(query,model)
        pairs = comparisons(anchor,query,projections,protected=protect,with_control=True)
        pairs.to_parquet(OUT/f'{name}_pairs.parquet',index=False)
        report[name] = {channel:grade(baseline,anchor,truth,decisions(pairs,channel))
                        for channel in ['observed','donor']}
        report[name]['protected_heads'] = len(protect)
        report[name]['compared_queries'] = pairs.loc[pairs.channel.eq('observed'),'molecule_id'].nunique()
        print(name,report[name],flush=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
