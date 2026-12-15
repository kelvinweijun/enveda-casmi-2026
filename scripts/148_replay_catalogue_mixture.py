"""Transfer the externally calibrated candidate mixture to the native public-worker replay."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_mixture import agreed_tail, fuse

runner = import_module('130_validate_calibrated_pubchem_channel')
OUT = ROOT/'analog_research/catalogue_mixture'


def top(x, by):
    return x.sort_values(by,ascending=False,kind='stable').drop_duplicates('identity').identity.head(25).tolist()


def main(stress, export_choices=False, include_outsider=False):
    model = json.loads((OUT/'frozen_model.json').read_bytes())
    all_meta = pd.read_parquet(runner.PANEL/'main_candidates.parquet')
    formulas = all_meta.loc[all_meta.is_truth].drop_duplicates('molecule').set_index('molecule').formula
    meta = all_meta.query('rank <= 25').sort_values('rank',kind='stable')
    bases = {n:dict(tuple(s.groupby('molecule',observed=True))) for n,s in meta.groupby('scenario',observed=True)}
    old = pd.read_parquet(ROOT/'analog_research/pubchem_consensus/fold_safe/ranks.parquet')
    results = {n:[] for n in bases}
    choices = []
    def capture(name,mid,base,parent,spectrum,documents,truth,outsider=None):
        choices.append(dict(domain=name,molecule=mid,formula=formulas.at[mid],library_max=float(base.lib_max.iat[0]),
                            truth=sorted(truth),outsider=outsider,
                            channels=dict(parent=parent,library=spectrum,documentation=documents)))
    for mid,g in runner.windows(fold_safe=True,documentation=True):
        if stress=='low_documentation' and g.is_truth.any():
            rival = g.loc[~g.is_truth & np.isfinite(g.fpnet_score)]
            if not rival.empty:
                strong = rival.loc[rival.fpnet_score.ge(rival.fpnet_score.quantile(.95))]
                g = g.copy()
                for field in ('pop','documentation'):
                    g.loc[g.is_truth,field] = np.minimum(g.loc[g.is_truth,field],strong[field].median())
        if stress=='absent_from_database':
            g = g.loc[~g.is_truth]
        x = runner.shortlist(g,basic=False)
        if len(x):
            spectrum = top(x,'S')
            documents = top(x,'documentation')
        for name, source in bases.items():
            base = source[mid]
            removed = name=='structure_removed_from_pool'
            truth = {mid}|set(base.loc[base.is_truth,'candidate_key'])
            if len(x):
                truth.update(x.loc[x.is_truth,'identity'])
                pc,raw = runner.pubchem_list(x,'control',removed,None,None)
                mask = g.in_pool & (~g.is_truth if removed else True) & np.isfinite(g.fpnet_score)
                maximum = g.loc[mask,'fpnet_score'].max()
                parent = runner.merge(base,pc,maximum if np.isfinite(maximum) else -np.inf,raw,'control')
            else:
                parent = base.candidate_key.tolist()
            def rank(guesses):
                return next((i for i,k in enumerate(guesses,1) if k in truth),0)
            parent_rank = rank(parent)
            if stress=='none' and parent_rank!=old.at[(name,mid),'raw']:
                raise ValueError('The independent reader failed to reproduce the native control')
            if export_choices:
                outsider=pc.identity.iat[0] if len(x) and len(pc) else None
                capture(name,mid,base,parent,spectrum if len(x) else [],documents if len(x) else [],truth,outsider)
                continue
            controlled = len(x) and base.lib_max.iat[0]<.9
            if controlled:
                channels=dict(parent=parent,library=spectrum,documentation=documents)
                predicted = fuse(channels,model)
                predicted['agreed_tail']=agreed_tail(channels)
            else:
                predicted = dict(full=parent,cautious=parent,keep_first=parent,agreed_tail=parent)
            row = dict(molecule_id=mid,parent=parent_rank)
            for arm,picked in predicted.items():
                row[arm] = rank(picked)
                row[arm+'_head_edits'] = picked[:1]!=parent[:1]
            results[name].append(row)
    if export_choices:
        directory = ROOT/'analog_research/conditional_search'
        directory.mkdir(parents=True,exist_ok=True)
        observed = {(v['domain'],v['molecule']) for v in choices}
        for name,source in bases.items():
            for mid,base in source.items():
                if (name,mid) not in observed:
                    truth = {mid}|set(base.loc[base.is_truth,'candidate_key'])
                    capture(name,mid,base,base.candidate_key.tolist(),[],[],truth)
        if len(choices)!=sum(map(len,bases.values())):
            raise ValueError('Missing or repeated native search lists')
        stem='outsiders_' if include_outsider else 'native_'
        dest = directory/(stem+stress+'.json')
        if not include_outsider:
            for rec in choices:
                rec.pop('outsider')
        pending = dest.with_suffix('.partial')
        pending.write_text(json.dumps(choices)+'\n',encoding='utf8')
        pending.replace(dest)
        print(len(choices),'native search lists',stress,flush=True)
        return
    report = {}
    for name, records in results.items():
        rows = pd.DataFrame(records).set_index('molecule_id')
        missed = set(bases[name])-set(rows.index)
        for mid in missed:
            k = int(old.at[(name,mid),'raw'])
            rows.loc[mid] = dict(parent=k,full=k,cautious=k,keep_first=k,agreed_tail=k,full_head_edits=False,
                                 cautious_head_edits=False,keep_first_head_edits=False,agreed_tail_head_edits=False)
        tag = '' if stress=='none' else '_'+stress
        rows.to_parquet(OUT/('native_'+name+tag+'.parquet'))
        report[name] = {arm:dict(runner.paired(rows.parent,rows[arm]),head_edits=int(rows[arm+'_head_edits'].sum()))
                        for arm in ('full','cautious','keep_first','agreed_tail')}
        print(name,{k:(round(v['delta'],5),v['wins'],v['losses']) for k,v in report[name].items()},flush=True)
    (OUT/('native_worker'+tag+'_report.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stress',choices=('none','low_documentation','absent_from_database'),default='none')
    parser.add_argument('--export-choices',action='store_true')
    parser.add_argument('--include-outsider',action='store_true')
    args = parser.parse_args()
    main(args.stress,args.export_choices or args.include_outsider,args.include_outsider)
