"""Grade one bounded, two-source tail decision on independent frozen candidate inventories."""
from importlib import import_module
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_mixture import agreed_tail
from casmi.scoring_identity import composition,connectivity,scored_rank

DATA=ROOT/'analog_research'
OUT=DATA/'catalogue_mixture'
paired=import_module('106_validate_reference_margins').paired


def apply(parent,spectrum,docs):
    # Only the first three members of the two independent lists can be selected.
    source={s:connectivity(s) for s in [*spectrum[:3],*docs[:3]]}
    by_key={k:s for s,k in source.items() if k}
    inv={'library':[source[s] for s in spectrum[:3]],'documentation':[source[s] for s in docs[:3]]}
    common=set(inv['library'])&set(inv['documentation'])-{None}
    if not common:
        return parent
    possible={composition(by_key[k]) for k in common}
    keys=[]
    for i,s in enumerate(parent):
        k=connectivity(s) if composition(s) in possible else f'parent/{i}'
        keys.append(k)
        by_key[k]=s
    new=agreed_tail(dict(parent=keys,**inv))
    result=[by_key[k] for k in new]
    if result!=parent and (result[:2]!=parent[:2] or len(result)>25 or len(set(keys)-set(new))>1):
        raise ValueError('The bounded insertion changed a protected guess or lost multiple candidates')
    return result


def sources():
    pred=DATA/'pubchem_confirmation'
    smaller=json.loads((DATA/'diagnostic_fingerprints/MassBank_rankings.json').read_bytes())
    base=json.loads((pred/'anchors.json').read_bytes())
    db=json.loads((pred/'rankings.json').read_bytes())
    labels=pd.read_parquet(pred/'truth.parquet')
    for name,rows in labels.groupby('panel'):
        yield name, {m:(smaller[m].get('observed',[]) if name=='MassBank' else base[m],
                        db[m]['observed_documented'],db[m]['documentation'],row.answer)
                     for m,row in rows.iterrows()}
    gnps=json.loads((DATA/'full_pubchem/documented/rankings.json').read_bytes())
    labels=pd.read_parquet(DATA/'external_structure_benchmark/truth.parquet')
    yield 'GNPS', {m:(gnps[m]['baseline'],gnps[m]['observed_search'],gnps[m]['documentation_only'],s)
                   for m,s in labels.normalized_smiles.items()}
    for name,t,db in [('initial',DATA/'targetmol_holdout',DATA/'targetmol_database'),
                        ('prospective',DATA/'prospective_natural_products',DATA/'prospective_natural_products/database')]:
        labels=pd.read_parquet(t/'truth.parquet')
        anchors=json.loads((t/'anchors.json').read_bytes()) if name=='prospective' else {}
        records={}
        for m,s in labels.normalized_smiles.items():
            raw=json.loads((db/(m+'.json')).read_bytes())['ranks']
            parent=anchors[m].get('observed',[]) if name=='prospective' else raw['parent']
            records[m]=(parent,raw.get('library',[]),raw.get('documentation',[]),s)
        yield name,records


def main():
    report={}
    for name,data in sources():
        records=[]
        for mid,(parent,spectrum,docs,answer) in data.items():
            order=apply(parent,spectrum,docs)
            initial=scored_rank(parent,answer)
            actual=scored_rank(order,answer) if order!=parent else initial
            records.append(dict(molecule_id=mid,parent=initial,agreed=actual,changed=order!=parent))
        table=pd.DataFrame(records).set_index('molecule_id')
        report[name]=dict(paired(table.parent,table.agreed),edits=int(table.changed.sum()),
                          recovered=int((table.parent.eq(0)&table.agreed.gt(0)).sum()))
        table.to_parquet(OUT/(name+'_agreed_tail.parquet'))
        stats=report[name]
        print(name,stats['edits'],stats['wins'],stats['losses'],round(stats['delta'],5),flush=True)
    (OUT/'agreed_tail_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


def limits(before,after):
    """Largest possible gain and loss for a single true identity on the two fixed lists."""
    def reciprocal(order):
        ranks={}
        for pos,k in enumerate(order[:25],1):
            if k:
                ranks.setdefault(k,1./pos)
        return ranks
    old,new=reciprocal(before),reciprocal(after)
    delta=[new.get(k,0.)-old.get(k,0.) for k in set(old)|set(new)]
    return max([0.,*delta]),min([0.,*delta])


def headroom():
    samples={}
    for name,rows in sources():
        samples[name]=[]
        for parent,spectrum,docs,_ in rows.values():
            alt=apply(parent,spectrum,docs)
            if alt==parent:
                samples[name].append((0.,0.))
            else:
                samples[name].append(limits(list(map(connectivity,parent)),list(map(connectivity,alt))))
    native=json.loads((DATA/'conditional_search/native_none.json').read_bytes())
    for r in native:
        channels=r['channels']
        parent=channels['parent']
        alt=agreed_tail(channels) if r['library_max']<.9 else parent
        samples.setdefault('native_'+r['domain'],[]).append(limits(parent,alt))
    summary={}
    for name,observations in samples.items():
        bounds=pd.DataFrame(observations,columns=['ceiling','floor'])
        summary[name]=dict(molecules=len(bounds),changed=int(bounds.ceiling.gt(0.).sum()),
                           ceiling=float(bounds.ceiling.mean()),floor=float(bounds.floor.mean()))
        print(name,summary[name],flush=True)
    (OUT/'agreed_tail_headroom.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom',action='store_true')
    RDLogger.DisableLog('rdApp.*')
    if parser.parse_args().headroom:
        headroom()
    else:
        main()
