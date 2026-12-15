"""Replay the independent engine with all research identities removed from the official inputs."""
import ast
import base64
import io
import json
import sys
import zipfile
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import run
from casmi.scoring_identity import scored_rank

catalog=import_module('86_validate_mass_catalog')


def main():
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    research=ROOT/'analog_research'
    out=research/'catalogue_engine_replay'
    out.mkdir(exist_ok=True)
    package=json.loads((ROOT/'kaggle_catalogue_evidence/notebook.ipynb').read_bytes())
    tree=ast.parse(''.join(package['cells'][1]['source']))
    assignment=next(node for node in tree.body if isinstance(node,ast.Assign)
                    and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='data')
    data=base64.b64decode(ast.literal_eval(assignment.value.args[0]))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in ('documentation.npz','compact_forward.npz','compact_direct.npz'):
            (out/name).write_bytes(z.read(name))
    blocked_groups=json.loads((research/'fragment_difference_fit/fragment_difference_training.json').read_bytes())['withheld_groups']
    aliases=pd.read_parquet(catalog.replay.bench.CATALOG,columns=['identity_group','inchikey14'])
    blocked_keys=set(aliases.loc[aliases.identity_group.isin(blocked_groups),'inchikey14'])
    queries,targets=[],[]
    for name,folder,query,anchor in catalog.panels():
        truth=catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN,query)
        base=pd.read_csv(folder/'shadow_query_ranks.csv',dtype={'molecule_id':str}).set_index('molecule_id')
        queries.append(query.assign(molecule_id=name+'/'+query.molecule_id))
        for mid,text in truth.items():
            targets.append((name+'/'+mid,name,base.source.at[mid],text,int(base.anchor_rank.at[mid])))
    query=pd.concat(queries,ignore_index=True)
    truth=pd.DataFrame(targets,columns=['molecule_id','panel','source','answer','parent_rank']).set_index('molecule_id')
    prediction=run(query,catalog.replay.bench.TRAIN,research/'gnps_reference/gnps_cc0_trainschema.parquet',
                   next((research/'coconut_reference').glob('*.csv')),
                   research/'pubchemlite_reference/pubchemlite_structures.parquet',out,research/'forward480',out,
                   exclude_sources=('enveda-180','enveda-np-examples'),blocked_keys=blocked_keys)
    if set(prediction)!=set(truth.index):
        raise ValueError('Rows missing from independent benchmark')
    truth['rank']=[scored_rank(prediction[mid],entry.answer) for mid,entry in truth.iterrows()]
    truth.to_parquet(out/'confirmed.parquet')
    (out/'guesses.json').write_text(json.dumps(prediction),encoding='utf8')
    report={}
    for (name,src),frame in pd.concat([truth.assign(stratum='all'),truth.assign(stratum=truth.source)]).groupby(['panel','stratum']):
        rr=lambda s:float(np.mean(1./s.replace(0,np.inf)))
        report[f'{name}/{src}']={'n':len(frame),'mrr':rr(frame['rank']), 'recall25':float(frame['rank'].gt(0).mean()),
                                'parent_mrr':rr(frame.parent_rank),'top1':float(frame['rank'].eq(1).mean())}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in report.items() if k.endswith('/all')},flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
