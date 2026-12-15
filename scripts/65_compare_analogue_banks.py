"""Compare the single-scan and energy-matched banks, including candidates supported by both."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
bench = import_module('45_validate_analogue_neighbors')
evaluation = import_module('58_compare_edit_evidence')
RESEARCH = ROOT/'analog_research'


def load_bank(directory,panel):
    data = pd.read_parquet(RESEARCH/directory/f'{panel}_scores.parquet')
    data = data.dropna(subset=['key']).copy()
    data['priority'] = data.score + .2*data.analogue
    return data.sort_values(['molecule_id','priority','smiles'],ascending=[True,False,True]).drop_duplicates(['molecule_id','key'])


def merged_bank(original,expanded):
    a = original[['molecule_id','key','priority','smiles']].rename(columns={'priority':'original','smiles':'from_original'})
    b = expanded[['molecule_id','key','priority','smiles']].rename(columns={'priority':'expanded','smiles':'from_expanded'})
    joined = a.merge(b,on=['molecule_id','key'],how='outer',validate='one_to_one')
    joined['smiles'] = joined.from_original.fillna(joined.from_expanded)
    joined['priority'] = joined[['original','expanded']].max(axis='columns')
    # A candidate rediscovered under different reference sampling can survive slight bank-score differences.
    joined['consensus'] = joined.priority + .035 * (joined.original.notna() & joined.expanded.notna())
    return joined


def main():
    out=RESEARCH/'analogue_bank_comparison'
    out.mkdir(exist_ok=True)
    mapping=pd.read_parquet(bench.CATALOG,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
    historical=pd.read_csv(bench.OUT/'evaluation_labels.csv').set_index('molecule_id')
    independent=import_module('49_challenge_spectral_edits')
    _, new=independent.make_queries(mapping,set(historical.identity_group))
    new=new.set_index('molecule_id').rename(columns={'truth':'metric_identity'})
    for panel,labels in [('archive_and_shadow',historical),('prospective',new)]:
        old=load_bank('forward_edits',panel)
        expanded=load_bank('screening_forward_edits',panel)
        blended=merged_bank(old,expanded)
        ranks=labels[['source']].copy()
        for name,frame,column in [('single_scan',old,'priority'),('expanded',expanded,'priority'),
                                  ('union',blended,'priority'),('consensus',blended,'consensus')]:
            ranks[name]=evaluation.predicted_ranks(frame,labels.metric_identity,column)
        report={}
        for label,group in ranks.groupby('source'):
            report[label]={m:bench.validation.summarize(group.single_scan,group[m],group.single_scan.ne(group[m]))
                           for m in ('expanded','union','consensus')}
        ranks.to_csv(out/f'{panel}_ranks.csv')
        (out/f'{panel}_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(panel,{s:{k:round(v['delta'],5) for k,v in r.items()} for s,r in report.items()},flush=True)


if __name__=='__main__':
    main()
