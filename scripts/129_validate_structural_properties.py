"""Evaluate molecular property evidence on fixed native and external candidate lists."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.isomer_disagreement import donor_spectra
from casmi.scoring_identity import scored_rank
from casmi.structural_properties import ADDUCT, predict, property_ranks

fusion = import_module('125_validate_analogue_fusion')
retrieve = fusion.retrieval
OUT = ROOT / 'analog_research/structural_properties'


def validate(name, q, truth, anchors, library, models):
    signals = predict(q, models)
    donors = donor_spectra(q)
    scored = []
    for mid, answer in truth.items():
        anchor = anchors[mid]
        initial = scored_rank(anchor, answer)
        protected = library.get(mid, 0.) >= .825
        row = dict(molecule_id=mid, parent=initial, protected=protected)
        for channel, source in [('real', mid), ('donor', donors.get(mid))]:
            views = signals.get(source, [])
            if channel == 'real':
                row['adducts'] = len(views)
            variants = property_ranks(anchor, views, models)
            for arm, order in variants.items():
                if protected and arm != 'properties_only':
                    order = anchor
                if len(order) != len(anchor) or sorted(order) != sorted(anchor) or (arm == 'tail' and order[:1] != anchor[:1]):
                    raise ValueError('Property ranking changed the inventory or protected first guess')
                row[channel + '_' + arm] = initial if order == anchor else scored_rank(order, answer)
                row[channel + '_' + arm + '_changed'] = order != anchor
        scored.append(row)
    table = pd.DataFrame(scored).set_index('molecule_id')
    report = dict(n=len(table), eligible=int((table.adducts.gt(0) & ~table.protected).sum()))
    for arm in ('properties_only', 'tail', 'agreed_head'):
        report[arm] = {'measured': fusion.paired(table.parent, table['real_' + arm]),
                       'substitute': fusion.paired(table.parent, table['donor_' + arm]),
                       'measured_vs_substitute': fusion.paired(table['donor_' + arm], table['real_' + arm]),
                       'changed': int(table['real_' + arm + '_changed'].sum())}
    table.to_parquet(OUT / (name + '_ranks.parquet'))
    (OUT / (name + '_report.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(name, report['eligible'], {a: (report[a]['changed'], round(report[a]['measured']['delta'], 5),
          round(report[a]['measured_vs_substitute']['delta'], 5)) for a in ('properties_only', 'tail', 'agreed_head')},
          flush=True)


def main():
    models = {}
    for label in ADDUCT:
        with np.load(OUT / (label + '.npz'), allow_pickle=False) as saved:
            models[label] = dict(saved)
    for native in (False, True):
        q, _ = retrieve.panels(native)
        for name, truth, anchor, library in fusion.sources(native):
            validate(name, q.loc[q.molecule_id.isin(truth.index)].copy(), truth, anchor, library, models)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
