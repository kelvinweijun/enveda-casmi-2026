"""Replay an atom-pair isomer model against frozen candidate lists and substituted spectra."""
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_neighborhood import encode_spectra
from casmi.isomer_contrasts import GENERATORS, project_spectra, representation
from casmi.isomer_disagreement import donor_spectra, formula
from casmi.scoring_identity import scored_rank
from casmi.structural_properties import ADDUCT, spectral_matrix

bench = import_module('125_validate_analogue_fusion')
OUT = ROOT / 'analog_research/isomer_contrasts'


def predict(query, models):
    results = {}
    for mode, adduct in ADDUCT.items():
        rows = query.loc[query.adduct.eq(adduct)].reset_index(drop=True)
        if rows.empty:
            continue
        bank = encode_spectra(rows[['ms2_mzs','ms2_normalized_intensities','precursor_mz']]
                              .itertuples(index=False, name=None))
        for kind in GENERATORS:
            key = mode + '_' + kind
            model = models[key]
            valid = np.diff(spectral_matrix(bank, model['bins']).indptr) >= 3
            projected = project_spectra(bank, model)
            for mid, group in rows.groupby('molecule_id',sort=False).indices.items():
                indices = group[valid[group]]
                if len(indices):
                    results.setdefault(mid, {})[key] = projected[indices].mean(axis=0)
    return results


def rearrange(parent, signals, models):
    variants = {name: list(parent) for name in ('atom_pair','morgan','combined','head')}
    if not signals or len(parent) < 2:
        return variants
    n = min(12, len(parent))
    formulas = [formula(s) for s in parent[:n]]
    by_kind = {}
    scores, confident = [], []
    for kind in GENERATORS:
        candidates = np.stack([representation(s,kind) for s in parent[:n]])
        contributions = []
        for mode in ADDUCT:
            key = mode + '_' + kind
            if key not in signals:
                continue
            model = models[key]
            values = (candidates @ model['structural_axis']) @ signals[key]
            contributions.append(values * float(model['temperature']))
            confident.append((values[1] - values[0]) > float(model['confidence']))
        if contributions:
            by_kind[kind] = np.mean(contributions, axis=0)
            scores.append(by_kind[kind])
    if not scores:
        return variants
    by_kind['combined'] = np.mean(scores, axis=0)
    prior = -np.log(np.arange(1., n + 1.))
    for kind, score in by_kind.items():
        priority = prior + .5 * score
        for same in set(formulas[1:]) - {None, ''}:
            indices = [i for i in range(1,n) if formulas[i] == same]
            chosen = sorted(indices, key=lambda i: -priority[i])
            for target, source in zip(indices,chosen):
                variants[kind][target] = parent[source]
    variants['head'] = list(variants['combined'])
    if (formulas[0] and formulas[0] == formulas[1] and confident and all(confident)
            and by_kind['combined'][1] - by_kind['combined'][0] > np.log(4.)):
        i = variants['head'].index(parent[1])
        variants['head'][0], variants['head'][i] = variants['head'][i], variants['head'][0]
    return variants


def main():
    models = {}
    for mode in ADDUCT:
        for kind in GENERATORS:
            key = mode + '_' + kind
            with np.load(OUT / (key + '.npz'),allow_pickle=False) as file:
                models[key] = dict(file)
    for native in (False, True):
        all_query, _ = bench.retrieval.panels(native)
        for name, truth, anchors, strength in bench.sources(native):
            query = all_query.loc[all_query.molecule_id.isin(truth.index)]
            observed = predict(query, models)
            donors = donor_spectra(query)
            records = []
            for mid, answer in truth.items():
                parent = anchors[mid]
                initial = scored_rank(parent, answer)
                protect = strength.get(mid,0.) >= .825
                row = dict(molecule_id=mid, baseline=initial)
                for evidence, source in [('measured',mid), ('substitute', donors.get(mid))]:
                    for arm, ranking in rearrange(parent, observed.get(source, {}), models).items():
                        if protect:
                            ranking = parent
                        if sorted(ranking) != sorted(parent) or (arm != 'head' and ranking[:1] != parent[:1]):
                            raise ValueError('Isomer reranking changed inventory or protected leader')
                        row[evidence + '_' + arm] = initial if ranking == parent else scored_rank(ranking, answer)
                        row[evidence + '_' + arm + '_changed'] = ranking != parent
                        row[evidence + '_' + arm + '_head'] = ranking[:1] != parent[:1]
                records.append(row)
            table = pd.DataFrame(records).set_index('molecule_id')
            table.to_parquet(OUT / (name + '_ranks.parquet'))
            report = {}
            for arm in ('atom_pair','morgan','combined','head'):
                measured = 'measured_' + arm
                report[arm] = dict(measured=bench.paired(table.baseline,table[measured]),
                                   measured_vs_substitute=bench.paired(table['substitute_' + arm],table[measured]),
                                   changed=int(table[measured + '_changed'].sum()), new_heads=int(table[measured + '_head'].sum()))
            (OUT / (name + '_report.json')).write_text(json.dumps(report,indent=2) + '\n', encoding='utf8')
            print(name, {arm:(r['changed'],r['new_heads'],round(r['measured']['delta'],5),
                              round(r['measured_vs_substitute']['delta'],5)) for arm,r in report.items()},flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
