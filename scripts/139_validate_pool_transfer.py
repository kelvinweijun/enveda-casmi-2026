"""Compare candidate pools on a different spectrum encoder and independently frozen ranked lists."""
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fingerprint_agreement import condition_predictions
from casmi.pubchem_consensus import PRIOR_WEIGHTS, competing_pool
from casmi.pubchem_spectral_search import documentation_prior, search, shortlist
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'pubchem_consensus/transfer'
paired = import_module('106_validate_reference_margins').paired


def cohort():
    folder = DATA / 'pubchem_confirmation'
    truth = pd.read_parquet(folder / 'truth.parquet').query("panel != 'MassBank'")
    anchors = json.loads((folder / 'anchors.json').read_bytes())
    original = json.loads((folder / 'rankings.json').read_bytes())
    cache = DATA / 'pubchem_mass_calibration'
    q = pd.read_parquet(folder / 'queries.parquet')
    missing = [mid for mid in truth.index if not (cache / (mid + '.npy')).exists()]
    projection = condition_predictions(q.loc[q.molecule_id.isin(missing)], DATA / 'public_dec3/e112_code/model.pt') if missing else {}
    for mid, label in truth.iterrows():
        x = pd.read_parquet(folder / 'windows' / (mid + '.parquet'))
        ann = pd.read_parquet(folder / 'annotations' / (mid + '.parquet'))
        path = cache / (mid + '.npy')
        if path.exists():
            score = np.load(path,allow_pickle=False)
        elif mid in projection:
            _, vals = search(x.smiles.to_numpy(),{'query':projection[mid]})
            score = vals['query']
        else:
            score = np.full(len(x), -np.inf)
        yield label.panel,mid,x,ann,score,anchors[mid],original[mid]['observed_documented'],label.answer,False
    ref = DATA / 'full_pubchem'
    truth = pd.read_parquet(DATA / 'external_structure_benchmark/truth.parquet')
    original = json.loads((ref / 'documented/rankings.json').read_bytes())
    evidence = pd.read_parquet(DATA / 'external_structure_benchmark/catalogue_features.parquet')
    strong = set(zip(evidence.loc[evidence.reference.ge(1.2),'molecule_id'],evidence.loc[evidence.reference.ge(1.2),'smiles']))
    for mid, answer in truth.normalized_smiles.items():
        x = pd.read_parquet(ref / 'external' / (mid + '.parquet'))
        ann = pd.read_parquet(ref / 'external_annotations' / (mid + '.parquet'))
        with np.load(ref / 'external_ranked' / (mid + '.npz'),allow_pickle=False) as f:
            score = f['observed']
        anchor = original[mid]['baseline']
        yield 'GNPS',mid,x,ann,score,anchor,original[mid]['observed_search'],answer,(mid,anchor[0]) in strong


def judge(x,ann,scores,anchor,previous,answer,protect):
    r = scored_rank(anchor,answer)
    row = dict(parent=r, absolute=r, consensus=r, observed=False, incumbent_confirmed=False,
               challenger_confirmed=False, incumbent_truth=r==1, challenger_truth=False)
    if len(scores)!=len(x) or len(ann)!=len(x):
        raise ValueError('Candidate rows, annotations and scores do not align')
    good = np.isfinite(scores)
    if not good.any() or not anchor:
        return row
    x,ann,scores = x.loc[good],ann.loc[good].reset_index(drop=True),scores[good]
    z = (scores-np.median(scores))/max(.5,np.std(scores))
    pop = documentation_prior(ann) / .15
    inventory = x.smiles.to_numpy()
    s = z + .15*pop
    ranked = [smile for smile,_,_ in shortlist(inventory,s,25)]
    if ranked != previous:
        raise ValueError('The independently frozen database search did not reproduce')
    if protect:
        return row
    keys = {connectivity(v) for v in anchor}
    @lru_cache(maxsize=200)
    def key_at(j):
        return connectivity(inventory[j])
    ranked_rows = np.argsort(-s,kind='stable')
    leader = next((j for j in ranked_rows if key_at(int(j)) and key_at(int(j)) not in keys),None)
    if leader is None:
        return row
    ch = inventory[leader]
    selected = [ch,*anchor][:25]
    challenger = scored_rank(selected,answer)
    view = competing_pool(z,pop,key_at,keys)
    inside, best = view[.15]
    gaps = [z[leader] + w*pop[leader] - view[w][1] for w in PRIOR_WEIGHTS]
    supported = any(k is not None for k,_ in view.values())
    confirmed = supported and min(gaps) > .75
    documented = (ann.lpmid.iat[leader] >= np.log(3.) and ann.lsid.iat[leader] >= np.log(11.)
                  and scores[leader] >= np.quantile(scores,.98))
    if documented:
        row['absolute'] = challenger
        if confirmed:
            row['consensus'] = challenger
    row.update(observed=supported,incumbent_confirmed=inside == connectivity(anchor[0]) and best-s[leader] > .75,
               challenger_confirmed=confirmed,challenger_truth=challenger==1)
    return row


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records = []
    for name,mid,x,ann,scores,base,old,answer,protect in cohort():
        records.append(dict(panel=name,molecule_id=mid,**judge(x,ann,scores,base,old,answer,protect)))
    table = pd.DataFrame(records).set_index('molecule_id')
    table.to_parquet(OUT / 'ranks.parquet')
    report = {}
    for name,g in [('native_48',table.loc[table.panel.ne('GNPS')]),*table.groupby('panel')]:
        arms = {a:paired(g.parent,g[a]) for a in ('absolute','consensus')}
        arms['consensus_vs_absolute'] = paired(g.absolute,g.consensus)
        for flag in ('incumbent_confirmed','challenger_confirmed'):
            rows = g.loc[g[flag]]
            arms[flag] = dict(n=len(rows),main_correct=int(rows.incumbent_truth.sum()),outside_correct=int(rows.challenger_truth.sum()))
        report[name] = arms
        print(name,{a:(round(arms[a]['delta'],4),arms[a]['wins'],arms[a]['losses']) for a in ('consensus','consensus_vs_absolute')},
              arms['challenger_confirmed'],flush=True)
    (OUT / 'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
