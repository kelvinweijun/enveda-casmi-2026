"""Fit on 96 compounds, then grade an untouched formula-disjoint and secondary source panels."""
import argparse
from hashlib import sha256
from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_mixture import CHANNELS, agreed_tail, fit_mixture, fuse
from casmi.isomer_disagreement import formula
from casmi.scoring_identity import connectivity

DATA = ROOT/'analog_research'
OUT = DATA/'catalogue_mixture'
paired = import_module('106_validate_reference_margins').paired


def identities(channels):
    return {name:[connectivity(s) for s in channels.get(name, [])[:25]] for name in CHANNELS}


def rank(order, truth):
    return order.index(truth)+1 if truth in order[:25] else 0


def quiet_worker():
    RDLogger.DisableLog('rdApp.*')


def examples(folder, db):
    truths = pd.read_parquet(folder/'truth.parquet')
    anchors = json.loads((folder/'anchors.json').read_bytes()) if (folder/'anchors.json').exists() else {}
    orders = {}
    digest = sha256()
    for mid, row in truths.iterrows():
        s = row.normalized_smiles
        payload = json.loads((db/(mid+'.json')).read_bytes())
        order = payload['ranks']
        if 'parent' not in order:
            order['parent'] = anchors[mid].get('observed',[])
        orders[mid] = {k:order.get(k,[])[:25] for k in CHANNELS}
        digest.update(json.dumps([mid,s,row.stratum,orders[mid]]).encode())
    cache = folder/('scorer_lists_'+digest.hexdigest()[:16]+'.json')
    if cache.exists():
        return json.loads(cache.read_bytes())
    smiles = sorted({s for channels in orders.values() for order in channels.values() for s in order})
    with ProcessPoolExecutor(max_workers=4,initializer=quiet_worker) as pool:
        keys = dict(zip(smiles,pool.map(connectivity,smiles,chunksize=16)))
    records = {}
    for mid,row in truths.iterrows():
        channels = {k:[keys[s] for s in seq] for k,seq in orders[mid].items()}
        records[mid] = dict(channels=channels,truth=connectivity(row.normalized_smiles),
                            formula=formula(row.normalized_smiles),stratum=row.stratum)
    temp = cache.with_suffix('.partial')
    temp.write_text(json.dumps(records),encoding='utf8')
    temp.replace(cache)
    return records


def positions(records):
    return np.array([[rank(rec['channels'][k],rec['truth']) for k in CHANNELS] for rec in records.values()])


def grade(name, records, model_at):
    if not records:
        raise ValueError('No molecules to evaluate in '+name)
    rows = []
    for mid, item in records.items():
        channels = item['channels']
        proposed = fuse(channels, model_at(mid), protected=item.get('protected',False))
        if name.startswith('instrument'):
            proposed['agreed_tail'] = agreed_tail(channels)
            if proposed['agreed_tail'][:2] != channels['parent'][:2]:
                raise ValueError('Bounded insertion changed a protected guess')
        if len(channels['parent']) and proposed['keep_first'][:1] != channels['parent'][:1]:
            raise ValueError('The first-choice protection failed')
        if any(len(x)>25 or len(set(x))!=len(x) for x in proposed.values()):
            raise ValueError('The fusion repeated a structure or exceeded 25 guesses')
        truth = item['truth']
        rows.append(dict(molecule_id=mid, **{k:rank(v,truth) for k,v in {**channels,**proposed}.items()},
                         union=any(truth in v for v in channels.values())))
    table = pd.DataFrame(rows).set_index('molecule_id')
    table.to_parquet(OUT/(name+'_ranks.parquet'))
    out = {}
    for k in (*CHANNELS,*proposed):
        out[k] = dict(paired(table.parent, table[k]), recovered=int((table.parent.eq(0)&table[k].gt(0)).sum()),
                      lost=int((table.parent.gt(0)&table[k].eq(0)).sum()))
    out['union_coverage'] = int(table.union.sum())
    if name.startswith('instrument'):
        out['full_vs_documentation'] = paired(table.documentation, table.full)
        out['library_vs_documentation'] = paired(table.documentation, table.library)
    print(name, len(table), {k:(round(out[k]['mrr'],5),out[k]['top1'],out[k]['top25'])
                             for k in ('parent','full','cautious','keep_first')}, flush=True)
    return out


def other_sources():
    # Reuse independently frozen E112 searches. The library-trained model changes
    # on these panels. The reliability calibration remains fixed to the original 96.
    gnps = DATA/'full_pubchem/documented/rankings.json'
    source = json.loads(gnps.read_bytes())
    truth = pd.read_parquet(DATA/'external_structure_benchmark/truth.parquet')
    yield 'GNPS', {mid:dict(truth=connectivity(s), formula=formula(s), channels=identities(dict(parent=source[mid]['baseline'],
           library=source[mid]['observed_search'], documentation=source[mid]['documentation_only'])))
           for mid,s in truth.normalized_smiles.items()}
    path = DATA/'pubchem_confirmation'
    labels = pd.read_parquet(path/'truth.parquet')
    anchors = json.loads((path/'anchors.json').read_bytes())
    rankings = json.loads((path/'rankings.json').read_bytes())
    massbank_small = json.loads((DATA/'diagnostic_fingerprints/MassBank_rankings.json').read_bytes())
    for name, block in labels.groupby('panel'):
        records = {}
        for mid, row in block.iterrows():
            anchor = massbank_small[mid].get('observed',[]) if name=='MassBank' else anchors[mid]
            channels = dict(parent=anchor, library=rankings[mid]['observed_documented'],
                            documentation=rankings[mid]['documentation'])
            records[mid] = dict(truth=connectivity(row.answer), formula=formula(row.answer), channels=identities(channels))
        yield str(name), records


def run(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    file = OUT/'frozen_model.json'
    if mode in ('fit','calibrate'):
        saved = pd.read_parquet(DATA/'targetmol_database/ranks.parquet').sort_index()
        full = fit_mixture(saved[list(CHANNELS)].to_numpy())
        full['fit_ids_sha256'] = sha256('\n'.join(saved.index).encode()).hexdigest()
        full['fit_molecules'] = len(saved)
        temp = file.with_suffix('.partial')
        temp.write_text(json.dumps(full,indent=2)+'\n',encoding='utf8')
        temp.replace(file)
        if mode=='calibrate':
            print('Calibrated engine weights',dict(zip(CHANNELS,full['weights'])),flush=True)
            return
        training = examples(DATA/'targetmol_holdout', DATA/'targetmol_database')
        if not np.array_equal(positions(training),saved.loc[list(training),list(CHANNELS)].to_numpy()):
            raise ValueError('Canonical structure rankings differ from the recorded official-style grades')
        folds = {m:int.from_bytes(sha256(r['formula'].encode()).digest()[:4],'big')%5 for m,r in training.items()}
        models = {i:fit_mixture(positions({k:r for k,r in training.items() if folds[k]!=i})) for i in set(folds.values())}
        report = {'development_crossfit': grade('development_crossfit',training,lambda m:models[folds[m]])}
    else:
        full = json.loads(file.read_bytes())
        if mode == 'transfer':
            report = {name:grade(name,records,lambda _:full) for name,records in other_sources()}
        elif mode == 'instrument':
            folder = DATA/'tims_reference_validation'
            data = examples(folder,folder/'database')
            seen = {formula(s) for previous in ('targetmol_holdout','prospective_natural_products')
                    for s in pd.read_parquet(DATA/previous/'truth.parquet').normalized_smiles}
            if seen.intersection(row['formula'] for row in data.values()):
                raise ValueError('ReFRAME contains a previously evaluated TargetMol formula')
            report = {'all':grade('instrument',data,lambda _:full)}
            for label in sorted({r['stratum'] for r in data.values()}):
                subset = {key:r for key,r in data.items() if r['stratum']==label}
                report[label] = grade('instrument_'+label,subset,lambda _:full)
        else:
            folder = DATA/'prospective_natural_products'
            data = examples(folder,folder/'database')
            original = pd.read_parquet(DATA/'targetmol_holdout/truth.parquet')
            if {formula(s) for s in original.normalized_smiles} & {i['formula'] for i in data.values()}:
                raise ValueError('Calibration and prospective formulas overlap')
            report = {'prospective':grade('prospective',data,lambda _:full)}
    (OUT/(mode+'_report.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['calibrate','fit','prospective','transfer','instrument'])
    RDLogger.DisableLog('rdApp.*')
    run(cli.parse_args().mode)
