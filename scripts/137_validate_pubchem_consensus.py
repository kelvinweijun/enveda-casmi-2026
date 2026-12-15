"""Replay reciprocal confirmation of the main pool and PubChem proposals across three scenarios."""
import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.pubchem_consensus import competing_pool, promotion_votes
from casmi.within_pool_confirmation import reorder, stable_member

channel = import_module('130_validate_calibrated_pubchem_channel')
OUT = ROOT / 'analog_research/pubchem_consensus'
ARMS = ('veto','joint','joint_without_veto','documentation')


def mixture(table, arm, absent, baseline='raw'):
    def rr(s):
        return 1. / s.replace(0,np.inf)
    delta = (rr(table[arm]) - rr(table[baseline])).unstack('scenario').fillna(0.)
    absent_delta = delta.structure_removed_from_pool
    present_delta = .5 * (delta.reference_in_other_libraries + delta.structure_in_pool_no_reference)
    values = (absent * absent_delta + (1.-absent) * present_delta).to_numpy()
    boot = np.random.default_rng(261210).choice(values,(5000,len(values))).mean(axis=1)
    return dict(delta=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())


def main(fold_safe=False, prior_mode='full', within_pool=False):
    destination = OUT / 'fold_safe' if fold_safe else OUT
    if prior_mode != 'full':
        destination = destination / prior_mode
    if within_pool:
        destination = destination / 'within_pool'
    destination.mkdir(parents=True, exist_ok=True)
    original = pd.read_parquet(channel.OUT / 'ranks.parquet').set_index(['scenario','molecule_id'])
    panel = pd.read_parquet(channel.PANEL / 'panel.parquet').set_index('molecule')
    mc = pd.read_parquet(channel.PANEL / 'main_candidates.parquet').query('rank <= 25').sort_values('rank',kind='stable')
    bases = {name:dict(tuple(g.groupby('molecule',observed=True))) for name,g in mc.groupby('scenario',observed=True)}
    gd = pd.read_csv(channel.PANEL / 'gate_diagnostics.csv')
    best = gd.loc[gd.weight.eq(0.) & gd['mode'].eq('fp_only')].set_index('molecule').best_pool_fz
    table = original[['control_control']].rename(columns={'control_control':'raw'}).copy()
    if fold_safe or prior_mode != 'full':
        for scenario, lookup in bases.items():
            for mid, group in lookup.items():
                correct = group.loc[group.is_truth, 'rank']
                table.at[(scenario,mid),'raw'] = int(correct.iloc[0]) if len(correct) else 0
    tested = ('backed_second','backed_first') if within_pool else ARMS
    keep_arms = ('joint',*tested) if within_pool else tested
    for arm in keep_arms:
        table[arm] = table.raw
        table[arm + '_changed'] = False
    for mid, group in channel.windows(fold_safe=fold_safe):
        if prior_mode == 'basic':
            group = group.assign(pop=group.basic_pop)
        elif prior_mode == 'under_documented_truth' and group.is_truth.any() and (~group.is_truth).any():
            # A labeled stress test only. Give the true structure at most the median
            # documentation of other structures in this window with a high spectrum score.
            wrong = group.loc[~group.is_truth & np.isfinite(group.fpnet_score)]
            if len(wrong):
                similar = wrong.loc[wrong.fpnet_score.ge(wrong.fpnet_score.quantile(.95))]
                group = group.copy()
                group.loc[group.is_truth,'pop'] = np.minimum(group.loc[group.is_truth,'pop'],similar['pop'].median())
        x = channel.shortlist(group, basic=False)
        if x.empty:
            continue
        identity = x.identity.to_numpy()
        for scenario, lookup in bases.items():
            base = lookup[mid]
            removed = scenario == 'structure_removed_from_pool'
            truth = {mid} | set(base.loc[base.is_truth,'candidate_key']) | set(x.loc[x.is_truth,'identity'])
            pool = float(best.get(mid, np.nan))
            if not removed and (x.in_pool & x.is_truth).any():
                pool = np.nanmax([pool,x.loc[x.in_pool & x.is_truth,'fpnet_score'].max()])
            if fold_safe:
                # The published raw pool margin belongs to A+B. For fold zero,
                # reconstruct both sides from fold-zero scores in the observed tier.
                mask = group.in_pool & (~group.is_truth if removed else True) & np.isfinite(group.fpnet_score)
                pool = group.loc[mask,'fpnet_score'].max()
            pool = pool if np.isfinite(pool) else -np.inf
            pc, raw = channel.pubchem_list(x,'control',removed,panel.at[mid,'measured_neutral_mass'],None)
            if pc.empty or base.lib_max.iat[0] >= .9:
                continue
            rank = lambda order: next((i for i,k in enumerate(order,1) if k in truth),0)
            control = channel.merge(base,pc,pool,raw,'control')
            if not fold_safe and prior_mode == 'full' and rank(control) != table.at[(scenario,mid),'raw']:
                raise ValueError('The scored parent replay changed')
            table.at[(scenario,mid),'raw'] = rank(control)
            mask = x.in_pool & (~x.is_truth if removed else True)
            in_pool = set(x.loc[mask,'identity'])
            comparison = competing_pool(x.z.to_numpy(),x['pop'].to_numpy(),identity.__getitem__,in_pool)
            first = pc.iloc[0]
            votes = promotion_votes(first.S,first['pop'],first.fpnet_score - pool,
                                    base.candidate_key.iat[0],comparison)
            if within_pool:
                joint = channel.merge(base,pc,pool,raw,'control',promote_override=votes['joint'])
                decision = stable_member(x.z.to_numpy(),x['pop'].to_numpy(),identity.__getitem__,in_pool)
                variants = reorder(joint,decision,joint[0]==base.candidate_key.iat[0])
                table.at[(scenario,mid),'joint'] = rank(joint)
                for arm,order in zip(tested,variants):
                    if sorted(joint) != sorted(order):
                        raise ValueError('A supported pool member changed the inventory')
                    table.at[(scenario,mid),arm] = rank(order)
                    table.at[(scenario,mid),arm+'_changed'] = order != joint
                continue
            for arm, promote in votes.items():
                order = channel.merge(base,pc,pool,raw,'control',promote_override=promote)
                table.at[(scenario,mid),arm] = rank(order)
                table.at[(scenario,mid),arm + '_changed'] = order[:1] != control[:1]
    table.to_parquet(destination / 'ranks.parquet')
    report = {}
    baseline = 'joint' if within_pool else 'raw'
    for scenario,g in table.groupby(level='scenario'):
        report[scenario] = {arm: dict(channel.paired(g[baseline],g[arm]),changed=int(g[arm + '_changed'].sum())) for arm in tested}
        print(scenario, {a:(round(v['delta'],5),v['changed'],v['wins'],v['losses']) for a,v in report[scenario].items()}, flush=True)
    report['mixtures'] = {arm:{str(p):mixture(table,arm,p,baseline) for p in (0.,.1,.25,.5,.75,1.)} for arm in tested}
    (destination / 'report.json').write_text(json.dumps(report,indent=2) + '\n',encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold-safe',action='store_true')
    parser.add_argument('--prior-mode',choices=('full','basic','under_documented_truth'),default='full')
    parser.add_argument('--within-pool',action='store_true')
    opts = parser.parse_args()
    main(opts.fold_safe,opts.prior_mode,opts.within_pool)
