"""Test fragment evidence on held-out structures and against the submitted fingerprint policy."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.diagnostic_fingerprints import corroborated_head, load_models, predict
from casmi.fingerprint_agreement import condition_predictions, structure_bits
from casmi.isomer_disagreement import donor_spectra, rank_tail
from casmi.mass_catalog import candidates_by_mass
from casmi.pubchem_spectral_search import score_matrix, shortlist
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'diagnostic_fingerprints'
CHECKPOINT = DATA / 'public_dec3/e112_code/model.pt'
paired = import_module('106_validate_reference_margins').paired


def candidates(query):
    coconut = pd.read_parquet(DATA / 'mass_catalog/coconut.parquet', columns=['smiles', 'mass']).assign(catalog='COCONUT')
    lotus = pd.read_parquet(ROOT / 'tools/_lotus/candidates_lotus.parquet', columns=['smiles', 'monoisotopic_mass'])
    lotus = lotus.rename(columns={'monoisotopic_mass': 'mass'}).assign(catalog='LOTUS')
    return candidates_by_mass(query, pd.concat([coconut, lotus], ignore_index=True))


def retrieve_query(name, query, models):
    diagnostic = predict(query, models)
    donors = donor_spectra(query)
    pools = {mid: rows.drop_duplicates('smiles') for mid, rows in candidates(query).groupby('molecule_id')}
    # These fixed methods receive the identical exact-mass catalogue for each molecule.
    # TargetMol occurs in competition training, so its comparison uses only our target-purged model.
    pretrained = condition_predictions(query, CHECKPOINT) if name != 'TargetMol' else {}
    results = {}
    for mid in sorted(query.molecule_id.unique()):
        scores = {}
        group = pools.get(mid)
        if group is not None:
            smiles = group.smiles.to_numpy()
            bits = [structure_bits(s) for s in smiles]
            scores['mass'] = -group.error.to_numpy()
            for mode, pred, key in [('observed', diagnostic, mid), ('substitute', diagnostic, donors.get(mid)),
                                    ('pretrained', pretrained, mid)]:
                if key in pred:
                    scores[mode] = score_matrix(bits, pred[key])
            if 'pretrained' in scores and 'observed' in scores:
                a, b = scores['pretrained'], scores['observed']
                ok = np.isfinite(a) & np.isfinite(b)
                fused = np.full(len(a), -np.inf)
                if ok.any():
                    fused[ok] = a[ok] / max(1.e-7, a[ok].std()) + .5 * b[ok] / max(1.e-7, b[ok].std())
                scores['fused'] = fused
            results[mid] = {k: [s for s, _, _ in shortlist(smiles, values, 25)] for k, values in scores.items()}
        else:
            results[mid] = {}
    return results


def catalogue_test(models):
    panels = {'TargetMol': 'targetmol_holdout', 'GNPS': 'external_structure_benchmark', 'MassBank': 'massbank_external_panel'}
    reports = {}
    for name, path in panels.items():
        folder = DATA / path
        rankings = retrieve_query(name, pd.read_parquet(folder / 'queries.parquet'), models)
        (OUT / (name + '_rankings.json')).write_text(json.dumps(rankings) + '\n', encoding='utf8')
        truth = pd.read_parquet(folder / 'truth.parquet')
        if set(rankings) != set(truth.index):
            raise ValueError('Missing held-out molecules in ' + name)
        ranks = pd.DataFrame(index=truth.index)
        arms = ('mass', 'substitute', 'observed') if name == 'TargetMol' else ('mass', 'substitute', 'observed', 'pretrained', 'fused')
        for arm in arms:
            ranks[arm] = [scored_rank(rankings[m].get(arm, []), s) for m, s in truth.normalized_smiles.items()]
        reports[name] = {arm: paired(ranks.mass, ranks[arm]) for arm in arms}
        reports[name]['observed_vs_substitute'] = paired(ranks.substitute, ranks.observed)
        if 'fused' in ranks:
            reports[name]['fused_vs_pretrained'] = paired(ranks.pretrained, ranks.fused)
        ranks.to_parquet(OUT / (name + '_ranks.parquet'))
        print(name, {a: (round(reports[name][a]['mrr'], 4), reports[name][a]['top1']) for a in arms}, flush=True)
    (OUT / 'catalogue_report.json').write_text(json.dumps(reports, indent=2) + '\n', encoding='utf8')


def head_test(models):
    reports = {}
    for name, query, anchor, protected, truth, before in import_module('103_validate_isomer_disagreement').panels():
        trained = predict(query, models)
        projected = condition_predictions(query, CHECKPOINT)
        tail = rank_tail(anchor, projected)
        donors = donor_spectra(query)
        ranks = pd.DataFrame({'parent': before})
        ranks['fingerprint_tail'] = [scored_rank(tail[m], truth[m]) for m in ranks.index]
        reports[name] = {}
        for arm, sources in [('observed', {m: m for m in tail}), ('substitute', donors)]:
            changes = {}
            ranks[arm] = ranks.fingerprint_tail.copy()
            for mid, order in tail.items():
                if mid in protected:
                    continue
                alternate = corroborated_head(order, projected.get(mid), trained.get(sources.get(mid)))
                if alternate != order:
                    changes[mid] = alternate[0]
                    ranks.at[mid, arm] = scored_rank(alternate, truth[mid])
            reports[name][arm] = dict(paired(ranks.fingerprint_tail, ranks[arm]), changed_first=len(changes))
        ranks.to_parquet(OUT / (name + '_head_ranks.parquet'))
        print(name, 'compared with the submitted tail', {k: (r['changed_first'], r['wins'], r['losses'], round(r['delta'], 5))
              for k, r in reports[name].items()}, flush=True)
    (OUT / 'head_report.json').write_text(json.dumps(reports, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['catalogue', 'head'])
    setting = parser.parse_args().experiment
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    model = load_models(OUT)
    (catalogue_test if setting == 'catalogue' else head_test)(model)
