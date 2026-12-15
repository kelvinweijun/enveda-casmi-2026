"""Replay the fixed PubChem worker and its promotion gates before applying a calibrated mass likelihood."""
from functools import lru_cache
from importlib import import_module
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import formula_mass
from casmi.precursor_likelihood import precursor_priority

PANEL = ROOT / 'tools/_panel'
OUT = ROOT / 'analog_research/calibrated_pubchem_channel'
AGGRESSIVE, GENTLE = (2, 4, 6, 8, 10), (4, 8, 12, 16, 20)
paired = import_module('106_validate_reference_margins').paired


@lru_cache(maxsize=100000)
def mass(formula):
    return formula_mass(formula) if isinstance(formula, str) and re.fullmatch(r'(?:[A-Z][a-z]?\d*)+', formula) else np.nan


def calibration(measured, base):
    usable = {}
    for mid, order in base.items():
        masses = np.asarray([mass(s) for s in order.formula.iloc[:3]])
        if len(masses) == 3 and np.isfinite(masses).all() and np.ptp(masses) < .0001:
            error = (measured.at[mid, 'measured_neutral_mass'] / masses[0] - 1.) * 1.e6
            if abs(error) <= 12.:
                usable[mid] = error
    centers = {}
    for mid, row in measured.iterrows():
        ids = [m for m in usable if m != mid and measured.at[m, 'modes'] == row.modes]
        if len(ids) < 12:
            continue
        ids = sorted(ids, key=lambda m: abs(measured.at[m, 'measured_neutral_mass'] - row.measured_neutral_mass))[:60]
        obs = np.asarray([usable[m] for m in ids])
        center = np.median(obs)
        scale = max(.8, 1.4826 * np.median(np.abs(obs - center)))
        if scale <= 4. and abs(center) >= .4 * scale:
            centers[mid] = (center * len(ids) / (len(ids) + 6.), scale)
    return centers


def windows(fold_safe=False, documentation=False):
    values = pq.read_table(PANEL / 'panel_tier_formulas.parquet', columns=['tier_row', 'formula'])
    dictionary = values['formula'].combine_chunks().dictionary_encode()
    unique = np.asarray([mass(s) for s in dictionary.dictionary.to_pylist()])
    lookup = pd.Series(unique[dictionary.indices.to_numpy()], index=values['tier_row'].to_numpy(), dtype='float64')
    pc_cols = ['molecule','tier_row','partial_score','fpnet_score','connectivity','scorer_key','is_truth','in_pool']
    sig_cols = ['molecule','tier_row','lsid','lpmid','lotus_refs','np','src_mask']
    a = pq.ParquetFile(PANEL / 'pubchem_candidates.parquet').iter_batches(batch_size=32768, columns=pc_cols)
    b = pq.ParquetFile(PANEL / 'pubchem_signals.parquet').iter_batches(batch_size=32768, columns=sig_cols)
    extra = ()
    if fold_safe:
        columns = ['molecule','tier_row','ab_full','fold0_full','fold0_partial']
        extra = (pq.ParquetFile(PANEL / 'panel_fpnet_scores.parquet').iter_batches(batch_size=32768,columns=columns),)
    syn = np.load(ROOT / 'tools/_cov_arm/pop/pc_lsynonyms.npy', mmap_mode='r', allow_pickle=False)
    remainder = pd.DataFrame()
    finished = set()
    for left, right, *alternate in zip(a, b, *extra, strict=True):
        frame, sig = left.to_pandas(), right.to_pandas()
        if not (np.array_equal(frame.tier_row, sig.tier_row) and np.array_equal(frame.molecule, sig.molecule)):
            raise ValueError('Stored candidate and prior rows are not aligned')
        if alternate:
            scores = alternate[0].to_pandas()
            if not (np.array_equal(frame.tier_row,scores.tier_row) and np.array_equal(frame.molecule,scores.molecule)):
                raise ValueError('Stored fold-safe score rows are not aligned')
            valid = np.isfinite(frame.fpnet_score) & np.isfinite(scores.ab_full)
            if not np.allclose(frame.loc[valid,'fpnet_score'],scores.loc[valid,'ab_full'],atol=.025,rtol=1.e-4):
                raise ValueError('A+B logits do not reproduce on the fold-safe candidate inventory')
            frame['fpnet_score'] = scores.fold0_full.to_numpy()
            frame['partial_score'] = scores.fold0_partial.to_numpy()
        base = sig.lsid.to_numpy(float) + sig.lpmid.to_numpy(float)
        frame['basic_pop'] = base
        if documentation:
            from casmi.pubchem_spectral_search import documentation_prior
            frame['documentation'] = documentation_prior(sig)
        frame['pop'] = (base + .5 * ((sig.src_mask.to_numpy(int) & 1) != 0)
                        + (sig['np'].to_numpy() != 0) + .5 * np.log1p(sig.lotus_refs.to_numpy(float))
                        + .5 * syn[frame.tier_row.to_numpy()].astype(float))
        frame['mass'] = frame.tier_row.map(lookup)
        frame = pd.concat([remainder, frame], ignore_index=True)
        active = frame.molecule.iat[-1]
        remainder = frame.loc[frame.molecule.eq(active)].copy()
        for mid, group in frame.loc[frame.molecule.ne(active)].groupby('molecule', sort=False, observed=True):
            if mid in finished:
                raise ValueError('Candidate rows are not grouped by molecule')
            finished.add(mid)
            yield mid, group
    if len(remainder):
        yield remainder.molecule.iat[0], remainder


def shortlist(g, basic):
    fp = g.fpnet_score.to_numpy(float)
    partial = g.partial_score.to_numpy(float)
    pop = g['basic_pop' if basic else 'pop'].to_numpy()
    valid = np.isfinite(fp)
    n = int(valid.sum())
    if not n:
        return g.iloc[:0]
    if n > 5000:
        ix = np.argpartition(-np.where(valid, partial, -np.inf), 4999)[:5000]
    else:
        ix = np.flatnonzero(valid)
    count = min(n, 200)
    union = np.argpartition(-np.where(valid, pop, -np.inf), count - 1)[:count]
    x = g.iloc[np.union1d(ix, union)].copy()
    z = x.fpnet_score.to_numpy(float)
    x['z'] = (z - z.mean()) / (z.std() + 1.e-9)
    x['S'] = x.z + (.25 * x.basic_pop if basic else .15 * x['pop'])
    x['identity'] = np.where(x.scorer_key.eq(''), x.connectivity, x.scorer_key)
    return x


def pubchem_list(x, stage, removed, measured, offset):
    excluded = x.in_pool & (~x.is_truth if removed else True)
    if not (~excluded).any():
        return x.iloc[:0], -np.inf
    eligible = x.loc[~excluded]
    score = eligible.S.to_numpy(copy=True)
    if stage in ('fixed_mass', 'permuted_mass'):
        masses = eligible['mass' if stage == 'fixed_mass' else 'permuted_mass']
        score = precursor_priority(score, measured, masses)
    elif stage in ('raw_mass', 'calibrated') and offset is not None:
        center, scale = offset
        score = precursor_priority(score, measured, eligible.mass, center if stage == 'calibrated' else 0., scale)
    ordered = eligible.iloc[np.argsort(-score, kind='stable')].drop_duplicates('identity').head(25)
    return ordered, float(eligible.fpnet_score.max())


def merge(base, generated, max_pool, raw_outsider, prior_rule, *, promote_override=None):
    names = base.candidate_key.tolist()
    if generated.empty or base.lib_max.iat[0] >= .9:
        return names
    primary = generated.iloc[0]
    chan_rel = raw_outsider - max_pool
    leader_rel = primary.fpnet_score - max_pool
    if prior_rule == 'control':
        early = chan_rel > 600.
        promote = (primary.S > 6. and primary['pop'] >= 5.) or leader_rel > 150.
    else:
        threshold, minimum = (5., 5.) if prior_rule == 'P3' else (5.5, 8.)
        gate = primary.S + .10 * primary['pop']
        early = chan_rel > 600. or (prior_rule != 'P2' and gate > (4.5 if prior_rule == 'P3' else 5.))
        promote = (gate > threshold and primary['pop'] >= minimum) or leader_rel > 150.
    slots = AGGRESSIVE if early else GENTLE
    base_keys = set(names)
    others = [s for s in generated.identity.tolist() if s not in base_keys]
    ranked = []
    it, jt = 0, 0
    for position in range(1, 26):
        if position in slots and jt < len(others):
            ranked.append(others[jt])
            jt += 1
        elif it < len(names):
            ranked.append(names[it])
            it += 1
        elif jt < len(others):
            ranked.append(others[jt])
            jt += 1
    if promote_override is not None:
        promote = promote_override
    if promote:
        ranked = [primary.identity, *[s for s in ranked if s != primary.identity]][:25]
    return ranked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL / 'panel.parquet', columns=['molecule','modes','measured_neutral_mass']).set_index('molecule')
    mc = pd.read_parquet(PANEL / 'main_candidates.parquet')
    mc = mc.loc[mc['rank'].le(25)].sort_values('rank', kind='stable')
    bases = {name: dict(tuple(rows.groupby('molecule', observed=True))) for name, rows in mc.groupby('scenario', observed=True)}
    calibrants = {name: calibration(panel, source) for name, source in bases.items()}
    gd = pd.read_csv(PANEL / 'gate_diagnostics.csv')
    best = gd.loc[gd.weight.eq(0.) & gd['mode'].eq('fp_only')].set_index('molecule').best_pool_fz
    rows = []
    def grade(order, keys):
        return next((i for i, k in enumerate(order, 1) if k in keys), 0)
    for mid, g in windows():
        x = shortlist(g, basic=False)
        archived = shortlist(g, basic=True)
        if x.empty:
            continue
        # Assign the same decoy residual to every isomer of a formula. Keep the
        # seed independent of ranks, truth labels, and the pool-removal scenario.
        masses = np.unique(x.mass.dropna())
        rng = np.random.default_rng(int.from_bytes(sha256(mid.encode()).digest()[:8], 'little'))
        x['permuted_mass'] = x.mass.map(dict(zip(masses, rng.permutation(masses))))
        for scenario, source in bases.items():
            base = source[mid]
            removed = scenario == 'structure_removed_from_pool'
            params = calibrants[scenario].get(mid)
            truth = set(base.loc[base.is_truth, 'candidate_key']) | set(x.loc[x.is_truth, 'identity']) | {mid}
            max_pool = best.get(mid, np.nan)
            if not removed and (x.in_pool & x.is_truth).any():
                max_pool = np.nanmax([max_pool, x.loc[x.in_pool & x.is_truth, 'fpnet_score'].max()])
            max_pool = float(max_pool) if np.isfinite(max_pool) else -np.inf
            record = dict(molecule_id=mid, scenario=scenario, calibrated=params is not None)
            for stage in ('archive_order', 'control', 'raw_mass', 'calibrated', 'fixed_mass', 'permuted_mass'):
                data = archived if stage == 'archive_order' else x
                pc, raw = pubchem_list(data, stage, removed, panel.at[mid, 'measured_neutral_mass'], params)
                record[stage + '_pc'] = grade(pc.identity.tolist(), truth) if len(pc) else 0
                record[stage + '_first'] = pc.identity.iat[0] if len(pc) else None
                for rule in ('control', 'P1', 'P2', 'P3'):
                    order = merge(base, pc, max_pool, raw, rule)
                    record[stage + '_' + rule] = grade(order, truth)
            rows.append(record)
    table = pd.DataFrame(rows)
    # Molecules with empty windows keep the main list in every arm.
    for scenario, source in bases.items():
        present = set(table.loc[table.scenario.eq(scenario), 'molecule_id'])
        for mid in set(source) - present:
            base = source[mid]
            correct = base.loc[base.is_truth, 'rank']
            baseline = int(correct.iloc[0]) if len(correct) else 0
            r = dict(molecule_id=mid, scenario=scenario, calibrated=False)
            for stage in ('archive_order', 'control', 'raw_mass', 'calibrated', 'fixed_mass', 'permuted_mass'):
                r.update({stage + '_' + rule: baseline for rule in ('control','P1','P2','P3')})
                r[stage + '_pc'] = 0
            rows.append(r)
    table = pd.DataFrame(rows)
    table.to_parquet(OUT / 'ranks.parquet', index=False)
    report = {}
    for name, d in table.groupby('scenario'):
        if len(d) != len(panel):
            raise ValueError('A benchmark molecule disappeared')
        out = dict(calibrated=int(d.calibrated.sum()),
                   different_database_leader=int((d.archive_order_first.fillna('') != d.control_first.fillna('')).sum()))
        for arm in ('control_P1','control_P2','control_P3','raw_mass_control','calibrated_control',
                    'calibrated_P3','fixed_mass_control','permuted_mass_control'):
            out[arm] = paired(d.control_control, d[arm])
        out['calibrated_vs_raw'] = paired(d.raw_mass_control, d.calibrated_control)
        out['standalone_mass'] = paired(d.control_pc, d.calibrated_pc)
        out['fixed_vs_permuted'] = paired(d.permuted_mass_control, d.fixed_mass_control)
        report[name] = out
        print(name, out['calibrated'], out['different_database_leader'],
              {a: (round(out[a]['delta'],5), out[a]['wins'], out[a]['losses']) for a in
               ('control_P1','control_P3','calibrated_control','fixed_mass_control','fixed_vs_permuted')}, flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
