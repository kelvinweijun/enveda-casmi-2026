"""Separate candidate availability, spectrum matching and ranking in the held-out replays."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import raw_key
from casmi.scoring_identity import connectivity

catalog=import_module('86_validate_mass_catalog')


def main():
    RDLogger.DisableLog('rdApp.*')
    folder=ROOT/'analog_research/catalogue_engine_replay'
    truth=pd.read_parquet(folder/'confirmed.parquet')
    features=pd.read_parquet(folder/'catalogue_features.parquet')
    aliases=pd.read_parquet(catalog.replay.bench.CATALOG,columns=['inchikey14','scorer_key'])
    truth['key']=truth.answer.map(connectivity)
    lookup=aliases.loc[aliases.scorer_key.isin(truth.key)].groupby('scorer_key').inchikey14.agg(set)
    equivalents={m:lookup.get(row.key,set())|{raw_key(row.answer),row.key} for m,row in truth.iterrows()}
    correct=np.fromiter((k in equivalents[m] for m,k in zip(features.molecule_id,features.inchikey14)),bool)
    matched=features.loc[correct].groupby('molecule_id').reference.max()
    truth['raw_or_known_alias_present']=truth.index.isin(matched.index)
    truth['measured_support']=truth.index.map(matched).fillna(0.)
    truth['candidates']=truth.index.map(features.groupby('molecule_id').size())
    # A ranked match is definitive if an external tautomer was absent from the training alias map.
    truth['present']=truth.raw_or_known_alias_present | truth['rank'].gt(0)
    report={}
    for (panel, source),frame in pd.concat([truth.assign(stratum='all'),
                                           truth.assign(stratum=truth.source)]).groupby(['panel','stratum']):
        inside=frame.loc[frame.present]
        report[f'{panel}/{source}']={'n':len(frame),'known_candidate_present':int(frame.present.sum()),
            'ranked_top25':int(frame['rank'].gt(0).sum()),'ranked_first':int(frame['rank'].eq(1).sum()),
            'candidate_present_outside_top25':int((frame.present & frame['rank'].eq(0)).sum()),
            'true_candidate_has_reference_score':int(frame.measured_support.gt(0).sum()),
            'mrr_if_candidate_present':float((1./inside['rank'].replace(0,np.inf)).mean()) if len(inside) else None,
            'median_candidates':float(frame.candidates.median())}
    (folder/'retrieval_vs_ranking.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in report.items() if k.endswith('/all')},flush=True)


if __name__=='__main__':
    main()
