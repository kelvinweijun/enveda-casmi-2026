"""Measure exact recovery from sugar neutral losses on external and native recorded spectra."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.diagnostic_fingerprints import load_models, predict
from casmi.fingerprint_agreement import structure_bits
from casmi.nucleoside_retrieval import attach, observed_losses, proposals
from casmi.pubchem_spectral_search import score_matrix
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'nucleoside_retrieval'
MAPPING = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
paired = import_module('106_validate_reference_margins').paired


def chemistry_check():
    adenine = 'Nc1ncnc2[nH]cnc12'
    expected = {'ribose': 'Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O',
                'deoxyribose': 'Nc1ncnc2c1ncn2C1OC(CO)C(O)C1',
                'methylribose': 'Nc1ncnc2c1ncn2C1OC(CO)C(O)C1OC'}
    for sugar, target in expected.items():
        if not scored_rank(attach(adenine, sugar), target):
            raise ValueError('The generator did not recover the expected ' + sugar + ' connectivity')


def panels():
    specs = [('TargetMol', 'targetmol_holdout', 'diagnostic_fingerprints/TargetMol_rankings.json', 'observed'),
             ('GNPS', 'external_structure_benchmark', 'full_pubchem/documented/rankings.json', 'observed_search'),
             ('MassBank', 'massbank_external_panel', 'pubchem_confirmation/rankings.json', 'observed_documented')]
    for name, folder, source, arm in specs:
        truth = pd.read_parquet(DATA / folder / 'truth.parquet').normalized_smiles
        stored = json.loads((DATA / source).read_bytes())
        yield name, pd.read_parquet(DATA / folder / 'queries.parquet'), truth, {m: stored[m][arm] for m in truth.index}
    answers = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
    for name, _, q, anchor in import_module('86_validate_mass_catalog').panels():
        truth = answers.loc[answers.panel.eq(name), 'answer'].copy()
        truth.index = truth.index.str.split('/', n=1).str[1]
        yield name, q, truth, anchor


def evaluate(name, query, truth, anchors, library, models):
    table = pd.DataFrame({'parent': [scored_rank(anchors[m], s) for m, s in truth.items()]}, index=truth.index)
    report = {}
    projection = predict(query, models)
    for arm, displacement in [('observed', 0.), ('shifted', .23)]:
        losses = observed_losses(query, decoy_shift=displacement)
        generated = proposals(losses, library)
        products = {}
        for (mid, smiles), (strength, scans, sugar, base) in generated.items():
            products.setdefault(mid, []).append((smiles, strength, len(scans), sugar, base))
        ranks = table.parent.copy()
        inventory, generated_hits, top25, recovered, changed = {}, 0, 0, 0, 0
        for mid, rows in products.items():
            if mid not in projection:
                continue
            smiles = [r[0] for r in rows]
            score = score_matrix([structure_bits(s) for s in smiles], projection[mid])
            finite = np.isfinite(score)
            if not finite.any():
                continue
            priority = score / max(float(score[finite].std()), 1.e-5)
            priority += [np.log(max(.01, r[1])) + .35 * np.log(r[2]) for r in rows]
            ordered, seen = [], set()
            for j in np.argsort(-priority, kind='stable'):
                key = connectivity(smiles[j])
                if finite[j] and key and key not in seen:
                    seen.add(key)
                    ordered.append((smiles[j], *rows[j][1:]))
            if not ordered:
                continue
            guesses = [r[0] for r in ordered]
            inventory[mid] = ordered[:25]
            truth_rank = scored_rank(guesses, truth[mid])
            generated_hits += int(truth_rank > 0)
            top25 += int(0 < truth_rank <= 25)
            # Only reserve one early slot when two acquisitions support the loss or it exceeds half the base peak.
            best, signal, scans, _, _ = ordered[0]
            if (scans < 2 and signal < .5) or not anchors[mid]:
                continue
            if connectivity(best) in {connectivity(s) for s in anchors[mid][:25]}:
                continue
            order = (anchors[mid][:2] + [best] + anchors[mid][2:])[:25]
            changed += 1
            ranks.at[mid] = scored_rank(order, truth[mid])
            recovered += int(table.at[mid, 'parent'] == 0 and ranks.at[mid] > 0)
        table[arm] = ranks
        report[arm] = dict(paired(table.parent, ranks), detected=len({row[0] for row in losses}),
                           with_proposals=len(inventory), generated_hits=generated_hits, correct_top25=top25,
                           changed=changed, recovered=recovered)
        (OUT / (name + '_' + arm + '.json')).write_text(json.dumps(inventory), encoding='utf8')
    table.to_parquet(OUT / (name + '_ranks.parquet'))
    print(name, {a: (r['detected'],r['generated_hits'],r['changed'],r['recovered'],round(r['delta'],5))
                 for a,r in report.items()}, flush=True)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chemistry_check()
    cohorts = list(panels())
    mapping = pd.read_parquet(MAPPING, columns=['smiles', 'mono_mass', 'identity_group', 'inchikey14', 'scorer_key'])
    keys = set(json.loads((DATA / 'targetmol_holdout/excluded_keys.json').read_bytes()))
    for _, _, truth, _ in cohorts:
        for s in truth.unique():
            keys.update((connectivity(s), Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]))
    groups = mapping.loc[mapping.inchikey14.isin(keys) | mapping.scorer_key.isin(keys), 'identity_group']
    library = (mapping.loc[~mapping.identity_group.isin(groups) & mapping.mono_mass.between(60, 500)]
               .sort_values(['identity_group', 'inchikey14']).drop_duplicates('identity_group')
               .sort_values('mono_mass').reset_index(drop=True))
    models = load_models(DATA / 'diagnostic_fingerprints')
    report = {}
    for name, q, truth, anchors in cohorts:
        report[name] = evaluate(name, q, truth, anchors, library, models)
        (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
