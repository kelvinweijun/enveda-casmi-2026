"""Learn structure-dependent adduct evidence and test it on two untouched candidate lists."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from casmi.chemistry import TEST_ADDUCTS

PANELS = import_module('40_validate_reference_consensus')
CHANNELS = {
    'alkali': ('[M+Na]+', '[M+K]+'), 'ammonium': ('[M+NH4]+',),
    'formate': ('[M+CH2O2-H]-',), 'chloride': ('[M+Cl]-',),
}
POLARITY = {key: adducts[0][-1] for key, adducts in CHANNELS.items()}
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=False)


def structure_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ''
    elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
    features = np.r_[MORGAN.GetFingerprintAsNumPy(mol), rdMolDescriptors.CalcNumHBD(mol) / 5,
                     rdMolDescriptors.CalcNumHBA(mol) / 10, rdMolDescriptors.CalcTPSA(mol) / 100,
                     rdMolDescriptors.CalcNumRings(mol) / 5, rdMolDescriptors.CalcFractionCSP3(mol),
                     elements.count(7) / 5, elements.count(8) / 10, Chem.GetFormalCharge(mol)]
    return features.astype(np.float32), rdMolDescriptors.CalcMolFormula(mol)


def train_models(train_path, mapping, exclusions):
    data = pd.read_parquet(train_path, columns=['inchikey14', 'adduct'], filters=[('ingest_lib', '==', 'enveda-180')])
    data = data.loc[data.adduct.isin(TEST_ADDUCTS)].drop_duplicates()
    data['group'] = data.inchikey14.map(mapping.drop_duplicates('inchikey14').set_index('inchikey14').identity_group)
    if data.group.isna().any():
        raise ValueError('Unmapped training identities')
    data = data.loc[~data.group.isin(exclusions)]
    present = pd.crosstab(data.group, data.adduct).gt(0)
    meta = mapping.drop_duplicates('identity_group').set_index('identity_group').reindex(present.index)
    rng = np.random.default_rng(261120)
    # Fold 4 is kept out of all four fits. The two full-ranking panels are excluded from both partitions.
    train = rng.permutation(meta.index[meta.fold_identity.ne(4)])[:32000]
    check = rng.permutation(meta.index[meta.fold_identity.eq(4)])[:8000]
    ids = np.r_[train, check]
    if set(ids) & exclusions or set(train) & set(check):
        raise RuntimeError('Adduct model split leaked evaluation identities')
    all_x = [structure_features(s)[0] for s in meta.loc[ids, 'smiles']]
    valid = np.asarray([v is not None for v in all_x])
    matrix = csr_matrix(np.stack([v for v in all_x if v is not None]))
    ids = ids[valid]
    is_check = np.isin(ids, check)
    labels = present.reindex(ids)
    print(f'Prepared descriptors for {len(ids):,} independent training and calibration identities', flush=True)
    report, models = {}, {}
    for name, adducts in CHANNELS.items():
        allowed = labels.loc[:, labels.columns.str.endswith(POLARITY[name])].any(axis=1).to_numpy()
        y = labels.reindex(columns=list(adducts), fill_value=False).any(axis=1).to_numpy()
        fit = ~is_check & allowed
        val = is_check & allowed
        if y[fit].sum() < 30 or len(np.unique(y[val])) < 2:
            continue
        model = LogisticRegression(C=.2, solver='liblinear', max_iter=300, random_state=261120)
        model.fit(matrix[fit], y[fit])
        p = model.predict_proba(matrix[val])[:, 1]
        models[name] = dict(bias=float(model.intercept_[0]), weights=model.coef_[0].tolist())
        report[name] = dict(train=int(fit.sum()), train_positive=int(y[fit].sum()), holdout=int(val.sum()),
                            holdout_positive=int(y[val].sum()), prevalence=float(y[val].mean()),
                            roc_auc=float(roc_auc_score(y[val], p)), average_precision=float(average_precision_score(y[val], p)))
    return models, report


def score_panel(answers, queries, truth_slots, sources, models):
    if set(answers) != set(queries.molecule_id) or set(answers) != set(truth_slots):
        raise ValueError('Panel and ranks disagree')
    names = tuple(models)
    weights = np.asarray([models[name]['weights'] for name in names])
    bias = np.asarray([models[name]['bias'] for name in names])

    @lru_cache(maxsize=12000)
    def chemical_score(smiles):
        x, formula = structure_features(smiles)
        if x is None:
            return np.zeros(len(names)), ''
        return np.log(np.clip(expit(weights @ x + bias), .005, .995)), formula

    observations = queries.groupby('molecule_id').adduct.agg(set)
    groups, records = defaultdict(list), {}
    for mid, guesses in answers.items():
        obs = np.asarray([bool(observations[mid].intersection(CHANNELS[name])) for name in names])
        groups[sources[mid]].append(mid)
        # Limit changes to candidate positions 2-12 and within a molecular formula.
        # Thus elemental composition alone has identical likelihood for a compared pair.
        by_formula = defaultdict(list)
        values = []
        for i, smile in enumerate(guesses[1:12], 1):
            logp, formula = chemical_score(smile)
            values.append(logp)
            if formula:
                by_formula[formula].append(i)
        records[mid] = (obs, np.asarray(values), [v for v in by_formula.values() if len(v) >= 2])

    def evaluate(mid, evidence):
        truth = truth_slots[mid]
        if not evidence.any():
            return truth, False
        _, logp, sets = records[mid]
        result = truth
        changed = False
        for slots in sets:
            idx = np.asarray(slots)
            score = -1.5 * np.log(idx + 1) + logp[idx - 1][:, evidence].mean(axis=1)
            order = np.argsort(-score, kind='stable')
            changed |= bool(np.any(order != np.arange(len(idx))))
            if truth - 1 in slots:
                result = int(idx[np.flatnonzero(idx[order] == truth - 1)[0]]) + 1
        return result, changed

    table = pd.DataFrame.from_dict({mid: (sources[mid], truth_slots[mid], *evaluate(mid, item[0]),
                                         '|'.join(name for name, active in zip(names, item[0]) if active))
                                    for mid, item in records.items()}, orient='index',
                                   columns=['source', 'anchor_rank', 'proposed_rank', 'changed', 'observed_channels'])
    table.index.name = 'molecule_id'
    summary = {'all': PANELS.summarize(table.anchor_rank, table.proposed_rank, table.changed)}
    for src, part in table.groupby('source'):
        summary[src] = PANELS.summarize(part.anchor_rank, part.proposed_rank, part.changed)
    summary['with_observed_channel'] = int(table.observed_channels.ne('').sum())
    # Shuffle only informative profiles within each source. This controls for generic structure preferences.
    active = [[m for m in mids if records[m][0].any()] for mids in groups.values()]
    rr = lambda r: 1 / r if r else 0.0
    rng = np.random.default_rng(261120)
    null = []
    for _ in range(250):
        total = 0.0
        for mids in active:
            for mid, donor in zip(mids, rng.permutation(mids)):
                rank, _ = evaluate(mid, records[donor][0])
                total += rr(rank) - rr(truth_slots[mid])
        null.append(total / len(table))
    summary['shuffled_profile_mean_delta'] = float(np.mean(null))
    summary['shuffled_profile_interval'] = np.quantile(null, [.025, .975]).tolist()
    return table, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'tools/_compdl/train.parquet')
    parser.add_argument('--groups', type=Path, default=ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet')
    parser.add_argument('--archive', type=Path, default=ROOT / 'tools/_valmist')
    parser.add_argument('--shadow', type=Path, default=ROOT / 'anchor_control_results/shadow')
    parser.add_argument('--out', type=Path, default=ROOT / 'anchor_control_results/adduct_likelihood')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    RDLogger.DisableLog('rdApp.*')
    mapping = pd.read_parquet(args.groups, columns=['inchikey14', 'scorer_key', 'identity_group', 'fold_identity', 'smiles'])
    unique = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    shadow = pd.read_parquet(args.shadow / 'effective_query_spectra.parquet')
    labels = PANELS.recover_labels(args.train, shadow, unique)
    archive = pd.read_parquet(args.archive / 'val_test.parquet')
    archive['molecule_id'] = archive.molecule_id.astype(str)
    read = lambda name: json.loads((args.archive / name).read_text(encoding='utf-8'))
    old, keys, candidates = read('labels.json'), read('cand_keys.json'), read('cands.json')
    archive_slots = {mid: keys[mid].index(key) + 1 if key in keys[mid][:25] else 0 for mid, key in old.items()}
    excluded = {value[1] for value in labels.values()}
    lookup = set(old.values())
    archive_mapping = mapping.loc[mapping.inchikey14.isin(lookup) | mapping.scorer_key.isin(lookup)]
    if lookup - (set(archive_mapping.inchikey14) | set(archive_mapping.scorer_key)):
        raise ValueError('Could not exclude the full archive from adduct training')
    excluded |= set(archive_mapping.identity_group)
    models, predictive = train_models(args.train, mapping, excluded)
    if not models:
        raise ValueError('No adduct outcome has enough independent training examples')
    (args.out / 'model.json').write_text(json.dumps(models, separators=(',', ':')) + '\n', encoding='utf-8')
    src = pd.read_csv(args.shadow / 'shadow_query_ranks.csv').set_index('molecule_id')
    ranking = pd.read_csv(args.shadow / 'shadow_anchor.csv', dtype=str).set_index('molecule_id').smiles.str.split(';').to_dict()
    report = dict(rdkit=rdBase.rdkitVersion, excluded_groups=len(excluded), heldout_predictions=predictive, ranking={})
    for name, rows, obs, slots, sources in (
        ('shadow', ranking, shadow, src.anchor_rank.to_dict(), src.source.to_dict()),
        ('archive', candidates, archive, archive_slots, {mid: 'archived' for mid in old}),
    ):
        per_query, summary = score_panel(rows, obs, slots, sources, models)
        report['ranking'][name] = summary
        per_query.to_csv(args.out / f'{name}_ranks.csv')
        print(name, json.dumps(summary), flush=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
