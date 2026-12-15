"""Test whether inferred natural-product likeness resolves candidate-list isomers."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.isomer_disagreement import donor_spectra, formula
from casmi.natural_product_evidence import evidence, predict
from casmi.scoring_identity import scored_rank
from casmi.structural_properties import ADDUCT

bench = import_module('125_validate_analogue_fusion')
OUT = ROOT/'analog_research/spectral_naturalness'


def rerank(parent, scores, start, protected):
    if protected or len(parent)<=start+1:
        return list(parent)
    n = len(scores)
    result = list(parent)
    # Only reorder isomers of the same formula among the first twelve guesses.
    groups = {}
    for i,s in enumerate(parent[:n]):
        f = formula(s)
        if f and i>=start:
            groups.setdefault(f,[]).append(i)
    posterior = -np.log(np.arange(1.,n+1.)) + .5*np.clip(scores,-3.,3.)
    for indices in groups.values():
        order = sorted(indices,key=lambda i:-posterior[i])
        for target,source in zip(indices,order):
            result[target] = parent[source]
    return result


def validate(name,q,truth,anchors,strengths,models):
    view = predict(q,models)
    donors = donor_spectra(q)
    rows = []
    for mid,answer in truth.items():
        parent = anchors[mid]
        base = scored_rank(parent,answer)
        protected = strengths.get(mid,0.)>=.825
        s = parent[:12]
        prior,observed = evidence(s,view.get(mid,[]),models)
        _,placebo = evidence(s,view.get(donors.get(mid),[]),models)
        rec = dict(molecule_id=mid,parent=base,has_spectrum=mid in view,protected=protected)
        for arm,ev in [('structural_prior',prior),('measured',observed),('substitute',placebo)]:
            for pos,label in [(0,'all'),(1,'tail')]:
                order = rerank(parent,ev,pos,protected)
                rec[arm+'_'+label] = scored_rank(order,answer) if parent!=order else base
                rec[arm+'_'+label+'_edited'] = parent!=order
        rows.append(rec)
    table = pd.DataFrame(rows).set_index('molecule_id')
    results = {}
    for arm in ('structural_prior','measured','substitute'):
        for label in ('all','tail'):
            col = arm+'_'+label
            results[col] = dict(bench.paired(table.parent,table[col]), edited=int(table[col+'_edited'].sum()))
    results['measured_vs_substitute'] = bench.paired(table.substitute_all,table.measured_all)
    table.to_parquet(OUT/(name+'_ranks.parquet'))
    print(name, {k:round(results[k]['delta'],5) for k in ('structural_prior_all','measured_all',
          'measured_tail','measured_vs_substitute')},flush=True)
    return results


def main():
    models={}
    for mode in ADDUCT:
        with np.load(OUT/(mode+'.npz'),allow_pickle=False) as f:
            models[mode]=dict(f)
    report={}
    for native in (False,True):
        q,_ = bench.retrieval.panels(native)
        for name,truth,anchors,strengths in bench.sources(native):
            report[name]=validate(name,q.loc[q.molecule_id.isin(truth.index)],truth,anchors,strengths,models)
    (OUT/'rank_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
