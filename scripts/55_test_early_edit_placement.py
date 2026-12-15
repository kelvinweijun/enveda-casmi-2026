"""Calibrate early placement on new scaffolds and measure its benefits and costs as candidate coverage varies."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import metric_key_cached

bench = import_module('45_validate_analogue_neighbors')
OUT = ROOT / 'analog_research/early_edits'
FIELDS = ['strength','runner_up_gap','log_ties','log_parents','log_count']


def observations(frame, ids):
    rows = []
    for mid, g in frame.groupby('molecule_id', sort=False):
        g = g.sort_values(['score','smiles'], ascending=[False,True])
        leader = g.iloc[0]
        second = g.score.iat[1] if len(g) > 1 else 0.
        rows.append((mid, leader.smiles, leader.score, leader.score - second,
                     np.log1p(np.isclose(g.score,leader.score,atol=1e-7,rtol=0.).sum()),
                     np.log1p(leader.supporting_parents), np.log1p(len(g))))
    return pd.DataFrame(rows, columns=['molecule_id','smiles',*FIELDS]).set_index('molecule_id').reindex(ids)


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500, random_state=261127))


def fit(proposals=None, positive_ranks=None, out=OUT):
    data = ROOT / 'analog_research/prospective_edits'
    truth = pd.read_csv(data / 'paired_ranks.csv').set_index('molecule_id')
    table = pd.read_parquet(bench.CATALOG,columns=['identity_group','scaffold_group']).drop_duplicates()
    if not table.identity_group.is_unique:
        raise RuntimeError('An identity maps to several scaffold partitions')
    groups = truth.group.map(table.set_index('identity_group').scaffold_group)
    x = observations(pd.read_parquet(data / 'real_candidates.parquet') if proposals is None else proposals, truth.index)
    x = x.dropna(subset=['smiles'])
    labels = truth.real if positive_ranks is None else positive_ranks
    y = labels.loc[x.index].eq(1).astype(int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=261127)
    oof = np.zeros(len(x))
    for train, test in cv.split(x, y, groups.loc[x.index]):
        model = classifier().fit(x.iloc[train][FIELDS], y.iloc[train])
        oof[test] = model.predict_proba(x.iloc[test][FIELDS])[:,1]
    results = []
    for threshold in (.45,.60,.75):
        use = oof >= threshold
        results.append(dict(threshold=threshold, n=int(use.sum()), correct=int(y[use].sum()),
                            precision=float(y[use].mean()) if use.any() else None))
    # Predeclare a minimum OOF reliability for a proposal that can displace rank two.
    eligible = [r for r in results if r['n'] >= 8 and r['precision'] >= .65]
    threshold = eligible[0]['threshold'] if eligible else None
    model = classifier().fit(x[FIELDS], y)
    std, lr = model.steps[0][1], model.steps[1][1]
    report = dict(features=FIELDS, mean=std.mean_.tolist(), scale=std.scale_.tolist(),
                  coef=lr.coef_[0].tolist(), bias=float(lr.intercept_[0]), threshold=threshold,
                  oof=results, development=int(len(truth)), with_proposals=len(x), scaffold_groups=int(groups.nunique()))
    (out / 'calibration.json').write_text(json.dumps(report,indent=2) + '\n')
    pd.Series(oof,index=x.index,name='probability').reindex(truth.index,fill_value=0.).to_csv(out/'oof_confidence.csv')
    return model, threshold, results


def main():
    OUT.mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    model, threshold, calibration = fit()
    truth = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    a,_ = bench.inputs()
    b,_ = bench.inputs(ROOT / 'anchor_control_results/shadow509')
    lists = {**a, **b}
    frame = pd.read_parquet(ROOT / 'analog_research/targeted_edits/generated.parquet')
    obs = observations(frame, truth.index)
    ok = obs.smiles.notna()
    obs['p'] = 0.
    obs.loc[ok,'p'] = model.predict_proba(obs.loc[ok,FIELDS])[:,1]
    mapping = bench.catalog()
    known = dict(zip(mapping.smiles, mapping.scorer_key))
    def key(s):
        if s not in known:
            known[s] = metric_key_cached(s)
        return known[s]
    records = []
    for mid, row in truth.iterrows():
        candidates = [key(s) for s in lists[mid]]
        anchor = candidates.index(row.metric_identity) + 1 if row.metric_identity in candidates else 0
        proposed = anchor
        missing_rank, applied = 0, False
        chosen = bool(threshold is not None and obs.at[mid,'p'] >= threshold)
        proposal = key(obs.at[mid,'smiles']) if chosen else None
        if proposal and proposal not in candidates:
            actual = (candidates[:1] + [proposal] + candidates[1:])[:25]
            proposed = actual.index(row.metric_identity) + 1 if row.metric_identity in actual else 0
            applied = True
        # Withhold the one answer identity from every shortlist. Eligibility uses generator features alone.
        if proposal and proposal == row.metric_identity:
            missing_rank = 2
        records.append((mid,row.source,anchor,proposed,missing_rank,chosen,applied,obs.at[mid,'p']))
    paired = pd.DataFrame(records,columns=['molecule_id','source','anchor','proposed','absent_rank','eligible','applied','p']).set_index('molecule_id')
    ref = pd.read_csv(ROOT / 'anchor_control_results/shadow509/shadow_query_ranks.csv').set_index('molecule_id').anchor_rank
    if not paired.loc[ref.index,'anchor'].equals(ref):
        raise ValueError('Actual 0.509 rankings did not reproduce')
    report = {}
    for src, rows in paired.groupby('source'):
        real = bench.validation.summarize(rows.anchor, rows.proposed, rows.applied)
        absent = float(rows.absent_rank.gt(0).mean() / 2)
        covered = rows.loc[rows.anchor.gt(0)]
        covered_delta = float((1 / covered.proposed.replace(0,np.inf) - 1 / covered.anchor).mean()) if len(covered) else 0.
        break_even = max(0., -covered_delta) / (absent - covered_delta) if absent > max(covered_delta, 0.) else None
        report[src] = dict(actual=real, eligible=int(rows.eligible.sum()), absent_mrr=absent,
                           absent_rescues=int(rows.absent_rank.gt(0).sum()), covered_delta=covered_delta,
                           break_even_absence_rate=break_even)
    paired.to_csv(OUT / 'paired_ranks.csv')
    (OUT / 'report.json').write_text(json.dumps(report,indent=2) + '\n')
    print('OOF', calibration, 'threshold', threshold, flush=True)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
