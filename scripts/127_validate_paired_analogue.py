"""Evaluate measured analogue-pair evidence, controlling for chemical similarity and unrelated spectra."""
import argparse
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
from casmi.diagnostic_fingerprints import load_models, predict
from casmi.fingerprint_agreement import condition_predictions
from casmi.paired_analogue import pair_channels, paired_ranking, standardize
from casmi.scoring_identity import scored_rank

DATA = ROOT / 'analog_research'
INPUT = DATA / 'paired_analogue_scans'
OUT = DATA / 'paired_analogue_ranking'
fusion = import_module('125_validate_analogue_fusion')
paired = fusion.paired
ARMS = ('structure', 'measured', 'substitute')


def signals(encoder):
    query = pd.read_parquet(INPUT / 'queries.parquet')
    refs = pd.read_parquet(INPUT / 'references.parquet')
    src = pd.concat([query[refs.columns], refs], ignore_index=True)
    if encoder == 'diagnostic':
        projected = predict(src, load_models(DATA / 'diagnostic_fingerprints'))
    else:
        projected = condition_predictions(src, DATA / 'public_dec3/e112_code/model.pt')
    mapping = pd.read_parquet(INPUT / 'pairs.parquet')
    ref_keys = mapping[['reference_id', 'reference_key']].drop_duplicates().set_index('reference_id').reference_key
    if not ref_keys.index.is_unique:
        raise ValueError('Ambiguous analogue reference identity')
    refs = refs.loc[refs.molecule_id.isin(projected)].set_index('molecule_id')
    refs['key'] = refs.index.map(ref_keys)
    projected = {k: standardize(v.mean(axis=0)) for k, v in projected.items()}
    controls = {}
    for rid, r in refs.iterrows():
        others = refs.loc[refs.adduct.eq(r.adduct) & refs.key.ne(r['key'])]
        if len(others):
            same_instrument = others.loc[others.instrument_type.eq(r.instrument_type)]
            choices = same_instrument if len(same_instrument) else others
            controls[rid] = (choices.precursor_mz - r.precursor_mz).abs().idxmin()
    groups = {}
    for r in mapping.itertuples(index=False):
        qid, rid = r.query_spectrum_id, r.reference_id
        if qid in projected and rid in controls:
            groups.setdefault(r.molecule_id, []).append((r.reference_smiles, r.cosine, projected[qid],
                                                        projected[rid], projected[controls[rid]]))
    return groups


def evaluate(name, truth, anchor, library, probes, work):
    rows = []
    changes = {k: 0 for k in ARMS}
    for mid, answer in truth.items():
        order = anchor[mid][:25]
        parent = scored_rank(order, answer)
        row = dict(molecule_id=mid, parent=parent, qualified=False)
        protected = library.get(mid, 0.) >= .825
        for scope in ('locked', 'free'):
            row.update({scope + '_' + arm: parent for arm in ARMS})
        head = order[:12]
        pairs = probes.get(mid)
        if len(head) >= 2 and pairs and not protected:
            evidence = pair_channels(head, pairs)
            row['qualified'] = True
            for scope in ('locked', 'free'):
                proposed = paired_ranking(head, evidence, first_protected=scope == 'locked')
                for arm in ARMS:
                    after = proposed[arm] + order[len(head):]
                    if sorted(after) != sorted(order) or (scope == 'locked' and after[0] != order[0]):
                        raise ValueError('Ranks modified a protected candidate or position')
                    if after != order:
                        row[scope + '_' + arm] = scored_rank(after, answer)
                        if scope == 'free':
                            changes[arm] += int(after[0] != order[0])
        rows.append(row)
    table = pd.DataFrame(rows).set_index('molecule_id')
    report = {'qualified': int(table.qualified.sum()), 'changed_first': changes}
    for scope in ('locked', 'free'):
        scored = {arm: table[scope + '_' + arm] for arm in ARMS}
        report[scope] = {a: paired(table.parent, values) for a, values in scored.items()}
        report[scope]['measured_vs_structure'] = paired(scored['structure'], scored['measured'])
        report[scope]['measured_vs_substitute'] = paired(scored['substitute'], scored['measured'])
    table.to_parquet(work / (name + '_ranks.parquet'))
    (work / (name + '_report.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(name, report['qualified'], {scope: [(a, round(report[scope][a]['delta'], 5)) for a in
                                           ('measured', 'measured_vs_structure', 'measured_vs_substitute')]
                                   for scope in ('locked', 'free')}, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--encoder', choices=('diagnostic', 'E112'), default='diagnostic')
    args = cli.parse_args()
    groups = signals(args.encoder)
    work = OUT / args.encoder
    work.mkdir(parents=True, exist_ok=True)
    for native in (False, True):
        for name, truth, anchors, lib in fusion.sources(native):
            # E112 was trained on structures in the official collection. External panels are the clean encoder test.
            if args.encoder == 'E112' and (native or name == 'TargetMol'):
                continue
            evaluate(name, truth, anchors, lib, groups, work)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main()
