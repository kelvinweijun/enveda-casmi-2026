"""Measure saved 0.509 pipeline stages against their shared held-out structures."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import scored_rank

bench = import_module('45_validate_analogue_neighbors')
labels = import_module('59_verify_rank_compaction')
SHADOW = ROOT/'anchor_control_results/shadow509'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shadow',type=Path,default=SHADOW)
    args = parser.parse_args()
    shadow = args.shadow
    RDLogger.DisableLog('rdApp.*')
    query = pd.read_parquet(shadow/'effective_query_spectra.parquet')
    truth = labels.resolve_smiles(bench.TRAIN,query)
    stages = {
        'core': 'submission_pre_n035net',
        'network': 'submission_pre_apex_extlib',
        'library_and_tail': 'submission_pre_aprior',
        'adduct_and_uniqueness': 'submission_pre_npx',
        'np_catalog': 'submission_pre_e180x',
        'screening_catalog': 'submission_before_vt',
        'virtual_products': None,
    }
    data = pd.read_csv(shadow/'shadow_query_ranks.csv').set_index('molecule_id')[['source','anchor_rank']]
    previous = None
    report = {}
    for name,file in stages.items():
        path = shadow/'layers'/f'{file}.csv' if file else shadow/'shadow_anchor.csv'
        predictions = pd.read_csv(path,dtype=str,keep_default_na=False).set_index('molecule_id').smiles
        if not predictions.index.is_unique or set(predictions.index)!=set(truth):
            raise ValueError(f'Stage {name} did not score the same molecules')
        data[name] = predictions.reindex(data.index).map(lambda s:s.split(';'))
        ranks = pd.Series({mid:scored_rank(g,truth[mid]) for mid,g in data[name].items()},dtype='int64')
        data[f'{name}_rank'] = ranks
        scores = {}
        for source, sub in [('all',data),*data.groupby('source')]:
            new = sub[f'{name}_rank']
            old = sub[f'{previous}_rank'] if previous else new
            changed = sub[name].ne(sub[previous]) if previous else np.zeros(len(sub),dtype=bool)
            scores[source] = bench.validation.summarize(old,new,changed)
        report[name] = scores
        previous = name
    if not data.anchor_rank.equals(data.virtual_products_rank):
        raise ValueError('Final metric replay disagrees with the known 0.509 validation ranks')
    data.drop(columns=list(stages)).to_csv(shadow/'layer_ranks.csv')
    (shadow/'layer_report.json').write_text(json.dumps(report,indent=2)+'\n')
    for stage,r in report.items():
        print(stage,{src:(round(v['mrr'],5),round(v['delta'],5)) for src,v in r.items()},flush=True)


if __name__=='__main__':
    main()
