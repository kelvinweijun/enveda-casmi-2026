"""Test spectral contradictions on fixed top-eight rankings without using answer membership."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.competitive_fragments import prepare, aligned

DATA = ROOT / 'analog_research'
DAY = DATA / 'silver_dec14'
OUT = DAY / 'reference_veto'
SOURCES = dict(GNPS='external_structure_benchmark', MassBank='massbank_external_panel',
               confirmation='outside_pool/confirmation', prospective_natural_products='prospective_natural_products',
               tims_reference_validation='tims_reference_validation')
IGNORE = dict(GNPS={'gnps'}, MassBank={'massbank'}, confirmation={'massbank'},
              prospective_natural_products={'pluskal_ms2'}, tims_reference_validation={'gnps'})


def shortlist():
    return [x for x in json.loads((DAY/'availability/input.json').read_bytes()) if x['panel']=='mixed']


def extract(rows):
    dest = OUT/'reference.parquet'
    if not dest.exists():
        keys = pa.array(sorted({k for r in rows for k in r['keys'] if k}))
        pf = pq.ParquetFile(ROOT/'tools/_compdl/train.parquet')
        cols = ['inchikey14','ingest_lib','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
        batches = []
        for b in pf.iter_batches(batch_size=16384, columns=cols, use_threads=False):
            b = b.filter(pc.is_in(b.column(0), value_set=keys))
            if len(b):
                batches.append(b)
        pq.write_table(pa.Table.from_batches(batches),dest)
    return pd.read_parquet(dest)


def spectrum(x):
    return prepare(x.ms2_mzs,x.ms2_normalized_intensities,x.precursor_mz)


def evidence(rows,refs):
    by_key = defaultdict(list)
    for r in refs.itertuples():
        spec = spectrum(r)
        if spec:
            by_key[r.inchikey14,r.adduct].append((r.ingest_lib,spec))
    queries = {}
    for src,path in SOURCES.items():
        df = pd.read_parquet(DATA/path/'queries.parquet')
        for mid,g in df.groupby('molecule_id'):
            queries[mid] = [(x.adduct,s) for x in g.itertuples() if (s:=spectrum(x))]
    records = []
    for item in rows:
        mid = item['mid']
        scans = queries[mid]
        duplicates = {s[2] for _,s in scans}
        for i,k in enumerate(item['keys']):
            for mode in ['cross_library','enveda_only']:
                seen = {}
                for adduct,(mz,w,_) in scans:
                    if len(mz)<6:
                        continue
                    for src,(rm,rw,sig) in by_key[k,adduct]:
                        if sig in duplicates or src in IGNORE[item['source']] or (mode=='enveda_only' and src!='enveda-180'):
                            continue
                        v = aligned(mz,rm,rw)
                        score = float(v@w)
                        if score>=.999:
                            seen[sig] = None
                        elif seen.get(sig,0) is not None:
                            old = seen.get(sig,(0.,0))
                            seen[sig] = max(old,(score,int(np.count_nonzero(v))))
                results = [x for x in seen.values() if x is not None]
                score,hits = max(results,default=(0.,0))
                records.append(dict(mid=mid,mode=mode,rank=i+1,key=k,n=len(results),score=score,hits=hits))
    return pd.DataFrame(records)


def choose(item,ev,slot,method):
    """Return a one-based swap destination. No candidate truth is used here."""
    if len(ev)<=slot:
        return slot
    start = ev[slot-1]
    poor = start.n>=3 and start.score<.25
    if method in ('veto','joint') and not poor:
        return slot
    if slot==2 and ev[0].score>=.80:
        return slot
    for candidate in ev[slot:]:
        j = candidate.rank-1
        if not item['forms'][j] or item['forms'][j]!=item['forms'][slot-1]:
            continue
        if method=='veto':
            # Avoid rewarding a candidate simply because it has no references.
            if candidate.n>=3 and candidate.score<.25:
                continue
            if not item['neural'] or item['neural'][j] < item['neural'][slot-1]-.25:
                continue
        else:
            if candidate.score<.65 or candidate.hits<6 or candidate.score<start.score+.20:
                continue
        return candidate.rank
    return slot


def evaluate(rows,table):
    groups = {(mode,mid):list(g.sort_values('rank').itertuples())
              for (mode,mid),g in table.groupby(['mode','mid'])}
    audit = pd.read_csv(DAY/'recall/audit.csv').set_index('mid')
    answers = set(pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                                  columns=['scorer_key']).scorer_key)
    records = []
    for item in rows:
        mid = item['mid']
        original = item['base']
        a = audit.loc[mid]
        stratum = ('known' if a.identity in answers else 'unseen_pool' if a.in_pool else 'outside')
        for mode in table['mode'].unique():
            ev = groups.get((mode,mid),[])
            assert [r.key for r in ev]==item['keys']
            for slot in (1,2):
                for method in ('veto','positive','joint'):
                    dest = choose(item,ev,slot,method)
                    new = {dest:slot,slot:dest}.get(original,original)
                    delta = (1/new if new else 0)-(1/original if original else 0)
                    records.append(dict(mid=mid,source=item['source'],stratum=stratum,mode=mode,
                                        slot=slot,method=method,base=original,dest=dest,new=new,
                                        edited=dest!=slot,win=delta>0,loss=delta<0,delta=delta))
    d = pd.DataFrame(records)
    assert not ((d.base==0)&(d.new!=0)).any()
    d.to_csv(OUT/'replay.csv',index=False)
    s = d.groupby(['mode','slot','method','stratum']).agg(
        cases=('mid','size'),edits=('edited','sum'),wins=('win','sum'),losses=('loss','sum'),mrr=('delta','mean'))
    s.to_csv(OUT/'summary.csv')
    print(s[s.edits>0].to_string())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    rows = shortlist()
    assert len(rows)==369
    path = OUT/'evidence.csv'
    if not path.exists():
        refs = extract(rows)
        print(refs.ingest_lib.value_counts(),flush=True)
        evidence(rows,refs).to_csv(path,index=False)
    evaluate(rows,pd.read_csv(path,keep_default_na=False))
