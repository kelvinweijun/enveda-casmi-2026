"""Replay score-neutral duplicate removal against the actual Kaggle structure equivalence."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import compact, scored_rank

bench = import_module('45_validate_analogue_neighbors')


def resolve_smiles(train,query):
    scans = {}
    for row in query.itertuples(index=False):
        raw = int(row.spectrum_id.removeprefix('shadow_scan_'))
        scans.setdefault(row.molecule_id, (raw, row.precursor_mz))
    numbers = np.array(sorted(i for i,_ in scans.values()))
    by_number = {i: (mid,m) for mid,(i,m) in scans.items()}
    labels = {}
    offset = 0
    for b in pq.ParquetFile(train).iter_batches(batch_size=32768,use_threads=False,
                                              columns=['normalized_smiles','precursor_mz']):
        lo,hi = np.searchsorted(numbers,[offset,offset+len(b)])
        for position in numbers[lo:hi]:
            mid, precursor = by_number[position]
            i = position-offset
            if abs(b['precursor_mz'][i].as_py()-precursor) > 1e-8:
                raise RuntimeError('Shadow key mapped to a different training spectrum')
            labels[mid] = b['normalized_smiles'][i].as_py()
        offset += len(b)
    if len(labels)!=len(scans):
        raise RuntimeError('Could not recover all held-out reference structures')
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shadow',type=Path,default=ROOT/'anchor_control_results/shadow509')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    output = ROOT/'analog_research/rank_compaction'
    output.mkdir(exist_ok=True)
    candidates, query = bench.inputs(args.shadow)
    actual = pd.read_csv(args.shadow/'shadow_query_ranks.csv').set_index('molecule_id')
    answer = resolve_smiles(bench.TRAIN,query)
    rows = []
    for mid, old in candidates.items():
        new = compact(old)
        before, after = scored_rank(old,answer[mid]),scored_rank(new,answer[mid])
        if (before == 0) != (after == 0) or after > before:
            raise RuntimeError('Removing duplicates made the official score worse')
        rows.append((mid,before,after,len(old)-len(new),int(actual.at[mid,'anchor_rank'])))
    result = pd.DataFrame(rows,columns=['molecule_id','anchor','compact','removed','old_metric_anchor']).set_index('molecule_id')
    result['source']=actual.source
    report = bench.validation.summarize(result.anchor,result.compact,result.removed.gt(0))
    report.update(rdkit=rdBase.rdkitVersion, removed=int(result.removed.sum()),
                  changed_metric_start_ranks=int(result.anchor.ne(result.old_metric_anchor).sum()))
    result.to_csv(output/'shadow509_ranks.csv')
    (output/'shadow509_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
