"""Compare one-edit analogue retrieval with acquisition and neutral-loss corroboration."""

import argparse
import ast
import base64
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import lzma
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.analogue_support import reference_orders, relative_fragment
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'conjugate_retrieval'
TRAIN = ROOT / 'tools/_compdl/train.parquet'
MAPPING = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
PANELS = {'TargetMol': 'targetmol_holdout', 'GNPS': 'external_structure_benchmark',
          'MassBank': 'massbank_external_panel'}
PUBLIC_MODULES = {'analog_core.py': '1bdd246a392f3eaa0f4d63b9f68201ae21e53fa5202b25d480540506a9adf7db',
                  'analog_gen.py': '32b323a033f12aec7dff5c04e05927077efa261d617b3ff066e264b6791385d9'}
ARMS = ('cosine', 'repeated', 'chemical', 'shifted')


def public_modules():
    source = ROOT / 'kaggle_sanpier531_final/casmi26-lb-0-531-neural-rank-1-swap.ipynb'
    nb = json.loads(source.read_bytes())
    cells = [''.join(c['source']) for c in nb['cells']]
    cell, = [s for s in cells if 'analog_ranker3.txt' in s and 'b85decode' in s and 'analog_core.py' in s]
    assets = ast.literal_eval(next(n for n in ast.walk(ast.parse(cell)) if isinstance(n, ast.Dict)))
    path = OUT / 'public_reference'
    path.mkdir(parents=True, exist_ok=True)
    for name, digest in PUBLIC_MODULES.items():
        payload = lzma.decompress(base64.b85decode(assets[name][1]))
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f'Unrecognized reference implementation in {name}')
        dest = path / name
        if not dest.exists() or dest.read_bytes() != payload:
            dest.write_bytes(payload)
    sys.path.insert(0, str(path))
    import analog_core
    import analog_gen
    return analog_core, analog_gen


def panels(native=False):
    if native:
        panels = {'archive': DATA / 'archive_replay/scored',
                  'development': ROOT / 'anchor_control_results/shadow509',
                  'independent': ROOT / 'anchor_control_results/shadow509_independent'}
        confirmed = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
        queries, labels = [], []
        for name, path in panels.items():
            q = pd.read_parquet(path / 'effective_query_spectra.parquet')
            if 'base_peak_intensity' in q:
                q = q.sort_values('base_peak_intensity', ascending=False, kind='stable')
            q = q.copy()
            q['molecule_id'] = name + '/' + q.molecule_id.astype(str)
            queries.append(q)
            t = confirmed.loc[confirmed.panel.eq(name), ['answer', 'panel']].rename(columns={'answer': 'normalized_smiles'})
            t['identity'] = t.normalized_smiles.map(connectivity)
            labels.append(t)
        q, truth = pd.concat(queries, ignore_index=True), pd.concat(labels)
        if set(q.molecule_id) != set(truth.index) or not truth.index.is_unique:
            raise ValueError('Native query and answer inventories differ')
        return q, truth
    queries, labels = [], []
    for name, folder in PANELS.items():
        queries.append(pd.read_parquet(DATA / folder / 'queries.parquet'))
        labels.append(pd.read_parquet(DATA / folder / 'truth.parquet')[['normalized_smiles', 'identity']].assign(panel=name))
    q, truth = pd.concat(queries, ignore_index=True), pd.concat(labels)
    if not truth.index.is_unique or set(q.molecule_id) != set(truth.index):
        raise ValueError('Ambiguous query or ground-truth identities')
    return q, truth


def excluded_keys(truth):
    keys = set(json.loads((DATA / 'targetmol_holdout/excluded_keys.json').read_bytes()))
    keys.update(truth.identity)
    for s in truth.normalized_smiles:
        keys.update((connectivity(s), Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]))
    mapping = pq.read_table(MAPPING, columns=['inchikey14', 'scorer_key', 'identity_group'])
    targets = pa.array(sorted(keys - {None}))
    groups = pc.unique(mapping.filter(pc.or_(pc.is_in(mapping['inchikey14'], value_set=targets),
                                             pc.is_in(mapping['scorer_key'], value_set=targets)))['identity_group'])
    excluded = mapping.filter(pc.is_in(mapping['identity_group'], value_set=groups))['inchikey14'].to_pylist()
    return keys | set(excluded)


@lru_cache(maxsize=50000)
def exact_mass(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return ExactMolWt(molecule) if molecule is not None else np.nan


def scan(native=False):
    ac, gen = public_modules()
    query, truth = panels(native)
    blocked = pa.array(sorted(excluded_keys(truth) - {None}))
    edits = gen.all_deltas(max_steps=1)
    labile = {round(abs(v), 5) for k, v in gen.EDIT_MASS.items()
              if k[1:] in {'Hex', 'dHex', 'Pen', 'GlcA', 'SO3', 'Mal', 'Ac'}}
    targets, packed, used = defaultdict(list), [], defaultdict(int)
    for r in query.itertuples(index=False):
        if r.adduct not in ac.ADDUCT_MASS or used[r.molecule_id] >= ac.MAX_QUERY_SPECTRA:
            continue
        mz, it = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(mz) < 3:
            continue
        used[r.molecule_id] += 1
        ix = len(packed)
        packed.append((r.molecule_id, r.spectrum_id, r.precursor_mz, mz, it))
        targets[r.adduct].extend((r.precursor_mz - d, ix, d) for d in edits)
    index = {adduct: np.asarray(sorted(items)) for adduct, items in targets.items()}
    keep = {}
    qualified_scans = 0
    columns = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz',
               'ms2_mzs', 'ms2_normalized_intensities']
    for batch_no, batch in enumerate(pq.ParquetFile(TRAIN).iter_batches(batch_size=8192, columns=columns)):
        allowed = pc.and_(pc.not_equal(batch['ingest_lib'], 'enveda-180'),
                          pc.invert(pc.is_in(batch['inchikey14'], value_set=blocked)))
        batch = batch.filter(allowed)
        prec = batch['precursor_mz'].to_numpy(zero_copy_only=False)
        adducts = batch['adduct'].to_numpy(zero_copy_only=False)
        for adduct in set(adducts) & index.keys():
            grid = index[adduct]
            ids = np.flatnonzero(adducts == adduct)
            low = np.searchsorted(grid[:, 0], prec[ids] - ac.PREC_TOL)
            high = np.searchsorted(grid[:, 0], prec[ids] + ac.PREC_TOL, side='right')
            eligible = high > low
            records = batch.take(pa.array(ids[eligible])).to_pylist()
            for r, lo, hi in zip(records, low[eligible], high[eligible]):
                p = r['precursor_mz']
                mass = exact_mass(r['normalized_smiles'])
                lm, li = ac.top_peaks(r['ms2_mzs'], r['ms2_normalized_intensities'], p)
                if len(lm) < 3 or not np.isfinite(mass):
                    continue
                qualified_scans += 1
                for _, ix, d in grid[lo:hi]:
                    mid, sid, qp, qm, qi = packed[int(ix)]
                    delta = qp - ac.ADDUCT_MASS[adduct] - mass
                    if abs(delta - d) > max(.006, 1e-5 * (qp - ac.ADDUCT_MASS[adduct])):
                        continue
                    cos, n = ac.modcos(qm, qi, lm, li, qp - p, ac.FRAG_TOL)
                    key = (mid, sid, r['inchikey14'])
                    if n < ac.MIN_MATCH or cos < ac.MIN_SCORE or (key in keep and keep[key][0] >= cos):
                        continue
                    product = decoy = 0.
                    if round(abs(d), 5) in labile:
                        fragments, intensities, target = (qm, qi, p) if d > 0. else (lm, li, qp)
                        product = relative_fragment(fragments, intensities, target)
                        decoy = relative_fragment(fragments, intensities, target + .23)
                    keep[key] = (cos, product, decoy, delta, r['normalized_smiles'])
        if (batch_no + 1) % 50 == 0:
            print(batch_no + 1, 'batches;', len(keep), 'qualifying pairs', flush=True)
    hits = pd.DataFrame([(*key, *value) for key, value in keep.items()],
                        columns=['molecule_id', 'scan', 'key', 'cosine', 'product', 'decoy', 'delta', 'smiles'])
    if set(hits.key) & set(blocked.to_pylist()):
        raise ValueError('A held-out identity entered the reference library')
    hits.to_parquet(OUT / 'hits.parquet', index=False)
    receipt = dict(query_molecules=len(truth), query_acquisitions=len(packed), excluded_raw_keys=len(blocked),
                   scanned_rows=pq.ParquetFile(TRAIN).metadata.num_rows, mass_compatible_scans=qualified_scans,
                   matched_pairs=len(hits), molecule_hits=hits.molecule_id.nunique(), neutral_losses=sorted(labile))
    (OUT / 'reference_scan.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    print(receipt, flush=True)


@lru_cache(maxsize=12000)
def products(smiles, edit):
    import analog_gen
    return tuple(sorted(analog_gen.generate(smiles, (edit,))))


def grade(native=False):
    from casmi.diagnostic_fingerprints import load_models, predict
    from casmi.fingerprint_agreement import structure_bits
    from casmi.pubchem_spectral_search import score_matrix, shortlist
    _, gen = public_modules()
    q, truth = panels(native)
    projections = predict(q, load_models(DATA / 'diagnostic_fingerprints'))
    hits = pd.read_parquet(OUT / 'hits.parquet')
    groups = dict(tuple(hits.groupby('molecule_id')))
    ranks, audit = [], {}
    for mid, label in truth.iterrows():
        refs = reference_orders(groups.get(mid, hits.iloc[:0]))
        for arm in (('cosine',) if native else ARMS):
            top = refs.sort_values(arm, ascending=False, kind='stable').head(12)
            structures = {}
            for j, r in enumerate(top.itertuples(index=False)):
                for edit, in gen.edit_paths(r.delta, .006, max_steps=1):
                    for s in products(r.smiles, edit):
                        structures.setdefault(s, j + 1)
            smiles = np.asarray(list(structures), dtype=object)
            order = []
            if len(smiles) and mid in projections:
                score = score_matrix([structure_bits(s) for s in smiles], projections[mid])
                order = [s for s, _, _ in shortlist(smiles, score, 25)]
            # Ground truth first enters the evaluation after each list is frozen.
            generated_rank = scored_rank(smiles, label.normalized_smiles)
            ranks.append(dict(molecule_id=mid, panel=label.panel, arm=arm, candidates=len(smiles),
                              rank=scored_rank(order, label.normalized_smiles),
                              reference_rank=structures[smiles[generated_rank-1]] if generated_rank else 0))
            audit.setdefault(mid, {})[arm] = dict(references=top.key.tolist(), guesses=order)
        if len(audit) % 50 == 0:
            print(len(audit), 'molecules ranked', flush=True)
    df = pd.DataFrame(ranks)
    df.to_parquet(OUT / 'ranks.parquet', index=False)
    (OUT / 'rankings.json').write_text(json.dumps(audit), encoding='utf8')
    report = {}
    for panel, cohort in df.groupby('panel'):
        base = cohort.loc[cohort.arm.eq('cosine')].set_index('molecule_id')
        report[panel] = {}
        for arm, group in cohort.groupby('arm'):
            group = group.set_index('molecule_id').loc[base.index]
            rr = 1. / group['rank'].replace(0, np.inf)
            diff = rr - 1. / base['rank'].replace(0, np.inf)
            ci = np.quantile(np.random.default_rng(261210).choice(diff, (5000, len(diff))).mean(1), [.025, .975])
            report[panel][arm] = dict(n=len(group), generated=int(group.reference_rank.gt(0).sum()),
                top25=int(group['rank'].gt(0).sum()), top1=int(group['rank'].eq(1).sum()), mrr=float(rr.mean()),
                difference=float(diff.mean()), wins=int(diff.gt(0).sum()), losses=int(diff.lt(0).sum()), ci95=ci.tolist(),
                changed_12=sum(set(audit[m][arm]['references']) != set(audit[m]['cosine']['references']) for m in group.index))
        print(panel, {name: (v['generated'], round(v['mrr'], 5), v['changed_12']) for name, v in report[panel].items()}, flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('scan', 'grade', 'both'))
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    if args.native:
        OUT = DATA / 'conjugate_retrieval_native'
    OUT.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog('rdApp.*')
    if args.action in ('scan', 'both'):
        scan(args.native)
    if args.action in ('grade', 'both'):
        grade(args.native)
