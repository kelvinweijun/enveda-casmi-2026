"""Freeze a source-balanced rank model and grade it on held formulas and instruments."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_mixture import agreed_tail
from casmi.search_reliability import fit,predict

bench=import_module('145_validate_catalogue_mixture')
DATA=ROOT/'analog_research'
OUT=DATA/'conditional_search'
FILE=OUT/'frozen_model.json'


def dump(path,value):
    pending=path.with_suffix('.partial')
    pending.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    pending.replace(path)


def convert(domain,data):
    return [dict(domain=domain,molecule=mid,truth=[row['truth']],formula=row['formula'],
                 channels=row['channels'],stratum=row.get('stratum','')) for mid,row in data.items()]


def native(kind):
    return json.loads((OUT/('native_'+kind+'.json')).read_bytes())


def reserved_native(molecular_formula):
    return int.from_bytes(sha256(('casmi-choice-v1/'+molecular_formula).encode()).digest()[:4],'big')%5<2


def verified_families():
    cached=OUT/'external_development.json'
    if cached.exists():
        return json.loads(cached.read_bytes())
    rows=convert('TargetMol',bench.examples(DATA/'targetmol_holdout',DATA/'targetmol_database'))
    for name,subset in bench.other_sources():
        rows.extend(convert(name,subset))
    dump(cached,rows)
    return rows


def remove_spectrum(row):
    return dict(row,channels={**row['channels'],'library':[]})


def calibrate():
    external=verified_families()
    clean=native('none')
    reserved={r['formula'] for r in clean if reserved_native(r['formula'])}
    reserved.update(r['formula'] for r in external if r['domain']=='independent')
    for test in ('tims_reference_validation','prospective_natural_products'):
        reserved.update(pd.read_parquet(DATA/test/'truth.parquet',columns=['formula']).formula)
    # A formula cannot train any model if any of its native scenarios is held out.
    external=[r for r in external if r['formula'] not in reserved]
    simulated=[]
    for rows,weight in [(clean,.75),(native('absent_from_database'),.25)]:
        simulated.extend(dict(r,weight=weight) for r in rows if r['formula'] not in reserved
                         and r['library_max']<.9 and r['channels']['library'])
    if not simulated or not external:
        raise ValueError('No disjoint development data')
    combined=external+simulated
    models=[fit(combined),fit(external),fit(simulated)]
    controls=[fit([remove_spectrum(r) for r in combined])]
    train_formulas=sorted(set(r['formula'] for r in combined))
    if set(train_formulas)&reserved:
        raise ValueError('A held-out formula entered the fit')
    model=dict(models=models,without_database_spectrum=controls,training_formulas=train_formulas,
               excluded_formulas=sorted(reserved),training_sources=pd.Series([r['domain'] for r in combined]).value_counts().to_dict(),
               different_native_training_structures=len({r['molecule'] for r in simulated}),
               training_external_structures=len({r['molecule'] for r in external}),
               ridge=.015,guarded_head_min_odds=1.75)
    dump(FILE,model)
    print('Frozen',len(train_formulas),'training formulas',model['different_native_training_structures'],
          'native structures and',model['training_external_structures'],'external/development structures',flush=True)
    return model


def evaluate(name,records,model):
    if set(model['training_formulas']) & {r['formula'] for r in records}:
        raise ValueError('Training and evaluation formulas overlap in '+name)
    ranks=[]
    for r in records:
        ch=r['channels']
        parent=ch['parent']
        conf=r.get('library_max')
        post=predict(ch,model['models'],conf)
        ablation=predict(remove_spectrum(r)['channels'],model['without_database_spectrum'],conf)
        earlier=agreed_tail(ch) if conf is None or conf<.9 else parent
        lists=dict(parent=parent,agreed_tail=earlier,without_database_spectrum=ablation['full'],**post)
        truth=set(r['truth'])
        row=dict(molecule=r['molecule'],formula=r['formula'])
        for arm,order in lists.items():
            row[arm]=next((i for i,k in enumerate(order[:25],1) if k in truth),0)
            row[arm+'_head_changes']=order[:1]!=parent[:1]
        ranks.append(row)
    tab=pd.DataFrame(ranks).set_index('molecule')
    if not tab.index.is_unique:
        raise ValueError('Each evaluation source must have one query per compound')
    tab.to_parquet(OUT/(name.replace('/','_and_')+'_ranks.parquet'))
    res={k:dict(bench.paired(tab.parent,tab[k]),head_changes=int(tab[k+'_head_changes'].sum()))
         for k in lists}
    res['full_vs_without_database_spectrum']=bench.paired(tab.without_database_spectrum,tab.full)
    res['guarded_vs_prior_tail']=bench.paired(tab.agreed_tail,tab.guarded_tail)
    print(name,len(tab),{k:round(res[k]['delta'],5) for k in ('full','guarded_head','guarded_tail')},flush=True)
    return res


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    model=calibrate() if mode=='fit' else json.loads(FILE.read_bytes())
    report={}
    if mode=='fit':
        external=verified_families()
        report['native_independent']=evaluate('native_independent',[r for r in external if r['domain']=='independent'],model)
        for kind in ('none','low_documentation','absent_from_database'):
            cases=[r for r in native(kind) if reserved_native(r['formula'])]
            for scenario in sorted({r['domain'] for r in cases}):
                name=kind+'_'+scenario
                report[name]=evaluate(name,[r for r in cases if r['domain']==scenario],model)
    else:
        folder=DATA/('prospective_natural_products' if mode=='prospective' else 'tims_reference_validation')
        cases=convert(mode,bench.examples(folder,folder/'database'))
        report['all']=evaluate(mode,cases,model)
        for label in sorted({r['stratum'] for r in cases}):
            report[label]=evaluate(mode+'_'+label,[r for r in cases if r['stratum']==label],model)
    report['model_sha256']=sha256(FILE.read_bytes()).hexdigest()
    dump(OUT/(mode+'_report.json'),report)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('fit','prospective','instrument'))
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main(cli.parse_args().mode)
