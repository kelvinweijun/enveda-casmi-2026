"""Test reserving a fourth guess for a natural-product candidate supported by two independent models."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.diagnostic_fingerprints import load_models
from casmi.scoring_identity import connectivity, scored_rank

validation = import_module('115_validate_diagnostic_fingerprints')
paired = validation.paired
DATA = ROOT / 'analog_research'
OUT = DATA / 'natural_product_rescue'


def consensus_candidate(order, rankings, channel):
    first = rankings.get('pretrained', [])
    other = rankings.get(channel, [])
    if len(order) < 3 or not first or not other:
        return order
    key = connectivity(first[0])
    if not key or key != connectivity(other[0]):
        return order
    current = [connectivity(s) for s in order]
    if key in current[:4]:
        return order
    result = [*order[:3], first[0], *[s for s, k in zip(order[3:], current[3:]) if k != key]]
    return result[:25]


def evaluate(name, anchor, proposals, truth):
    if set(anchor) != set(proposals) or set(anchor) != set(truth.index):
        raise ValueError('Incomplete ranking inventory for ' + name)
    table = pd.DataFrame(index=truth.index)
    table['parent'] = [scored_rank(anchor[m], s) for m, s in truth.items()]
    report = {}
    for arm in ('observed', 'substitute'):
        table[arm] = table.parent.copy()
        changed = 0
        for mid, order in anchor.items():
            result = consensus_candidate(order, proposals[mid], arm)
            if result != order:
                changed += 1
                if result[:3] != order[:3] or len(result) > 25:
                    raise ValueError('Natural-product rescue changed a protected guess')
                table.at[mid, arm] = scored_rank(result, truth[mid])
        report[arm] = dict(paired(table.parent, table[arm]), changed=changed,
                           recovered=int((table.parent.eq(0) & table[arm].gt(0)).sum()))
    table.to_parquet(OUT / (name + '_ranks.parquet'))
    print(name, {k: (r['changed'], r['wins'], r['losses'], round(r['delta'], 5), r['recovered'])
                 for k, r in report.items()}, flush=True)
    return report


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    models = load_models(validation.OUT)
    report = {}
    for name, api_name, folder, anchor_file, arm in [
        ('GNPS', 'GNPS', 'external_structure_benchmark', 'full_pubchem/documented/rankings.json', 'observed_search'),
        ('MassBank', 'MassBank', 'massbank_external_panel', 'pubchem_confirmation/rankings.json', 'observed_documented')]:
        truth = pd.read_parquet(DATA / folder / 'truth.parquet').normalized_smiles
        full = json.loads((DATA / anchor_file).read_bytes())
        proposals = json.loads((validation.OUT / (api_name + '_rankings.json')).read_bytes())
        anchor = {m: full[m][arm] for m in truth.index}
        report[name + '_pubchem'] = evaluate(name + '_pubchem', anchor, proposals, truth)
        if name == 'GNPS':
            baseline = json.loads((DATA / folder / 'rankings.json').read_bytes())['baseline']
            report['GNPS_catalogue'] = evaluate('GNPS_catalogue', baseline, proposals, truth)
    historical = import_module('86_validate_mass_catalog')
    answers = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
    for name, _, query, anchor in historical.panels():
        propose_path = OUT / (name + '_proposals.json')
        proposed = validation.retrieve_query(name, query, models)
        propose_path.write_text(json.dumps(proposed) + '\n', encoding='utf8')
        truth = answers.loc[answers.panel.eq(name), 'answer'].copy()
        truth.index = truth.index.str.split('/', n=1).str[1]
        report[name + '_parent'] = evaluate(name + '_parent', anchor, proposed, truth)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
