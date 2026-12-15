"""Measure whether candidate-specific predicted peaks improve reranking over cosine."""
import itertools
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.forward_spectrum import score_model

catalog = import_module('86_validate_mass_catalog')
MODEL = ROOT / 'analog_research/forward480'
OUT = ROOT / 'analog_research/diagnostic_forward'


def choose(anchor, evidence, score, slot, margin, *, require_cosine):
    proposed = dict(anchor)
    cosine = 'analogue' if score == 'diagnostic' else 'control'
    for mid, frame in evidence.groupby('molecule_id', sort=False):
        if frame['rank'].iat[-1] < slot:
            continue
        displaced = frame.iloc[slot - 1]
        same = frame.loc[frame.formula.eq(displaced.formula) & frame.eligible]
        if len(same) < 2:
            continue
        order = same.sort_values([score, 'rank'], ascending=[False, True])
        lead, rival = order.iloc[0], order.iloc[1]
        if lead['rank'] <= slot or lead[score] - rival[score] < margin:
            continue
        if require_cosine and lead[cosine] <= displaced[cosine]:
            continue
        base = anchor[mid].copy()
        selected = base.pop(int(lead['rank']) - 1)
        base.insert(slot - 1, selected)
        proposed[mid] = base
    return proposed


def compare(panel, slot, margin, score):
    anchor, evidence, truth, baseline = panel
    if score == 'diagnostic':
        real, swapped, witness = 'diagnostic', 'diagnostic_control', True
    else:
        real, swapped, witness = 'analogue', 'control', False
    outcomes = {}
    for name, channel in [('measured', real), ('substituted', swapped)]:
        proposed = choose(anchor, evidence, channel, slot, margin, require_cosine=witness)
        _, outcomes[name] = catalog.measure(anchor, baseline, proposed, truth)
    return outcomes


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(parents=True, exist_ok=True)
    panels = {}
    with threadpool_limits(limits=2, user_api='blas'):
        for name, folder, query, anchor in catalog.panels():
            truth = catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN, query)
            baseline = pd.read_csv(folder / 'shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
            evidence = score_model(anchor, query, MODEL, diagnostic=True)
            evidence.to_parquet(OUT / f'{name}_evidence.parquet', index=False)
            panels[name] = (anchor, evidence, truth, baseline)
            print('Scored', name, len(evidence), 'candidates', flush=True)
    report = {}
    for score, slot in itertools.product(('raw', 'diagnostic'), (1, 2)):
        trials = {margin: compare(panels['development'], slot, margin, score) for margin in (.025, .05, .08)}
        margin = max(trials, key=lambda v: (trials[v]['measured']['delta'], -trials[v]['measured']['losses']))
        report[f'{score}_rank{slot}'] = dict(margin=margin, development=trials[margin])
        for name in ('independent', 'archive'):
            report[f'{score}_rank{slot}'][name] = compare(panels[name], slot, margin, score)
    (OUT / 'paired_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for method, result in report.items():
        print(method, {name: (round(result[name]['measured']['delta'], 6),
                              round(result[name]['substituted']['delta'], 6))
                       for name in panels}, flush=True)


if __name__ == '__main__':
    main()
