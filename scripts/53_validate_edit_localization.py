"""Evaluate whether reference fragment shifts resolve otherwise tied structural edit positions."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import metric_key_cached
from casmi.edit_localization import rerank
from casmi.spectral_edits import targeted_search

bench = import_module('45_validate_analogue_neighbors')
independent = import_module('49_challenge_spectral_edits')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=['incumbent', 'prospective'])
    cli.add_argument('--site-prior', type=Path)
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out = ROOT / ('analog_research/site_prior' if args.site_prior else 'analog_research/localization')
    out.mkdir(exist_ok=True)
    catalog = pd.read_parquet(bench.CATALOG, columns=['identity_group', 'inchikey14', 'scorer_key', 'smiles', 'libs', 'mono_mass'])
    old = pd.read_csv(bench.OUT / 'evaluation_labels.csv').set_index('molecule_id')
    blocked = set(old.identity_group)
    if args.panel == 'prospective':
        query, truth = independent.make_queries(catalog, blocked)
        blocked |= set(truth.group)
        truth = truth.set_index('molecule_id')
        hits = targeted_search(bench.TRAIN, catalog, query, blocked)
        proposals = pd.read_parquet(independent.DEST / 'real_candidates.parquet')
        baseline = pd.read_csv(independent.DEST / 'paired_ranks.csv').set_index('molecule_id').real
    else:
        _, a = bench.inputs()
        _, b = bench.inputs(bench.SHADOW)
        query = pd.concat([a, b], ignore_index=True)
        truth = old.rename(columns={'metric_identity': 'truth'})
        data = ROOT / 'analog_research/targeted_edits'
        hits = pd.read_parquet(data / 'edit_window_hits.parquet')
        proposals = pd.read_parquet(data / 'generated.parquet')
        baseline = pd.read_csv(data / 'shadow495_ranks.csv').set_index('molecule_id').generated_rank
        baseline = baseline.where(baseline <= 25, 0)
    if args.site_prior:
        from casmi.site_prior import rerank_sites
        with np.load(args.site_prior,allow_pickle=False) as weights:
            scored = rerank_sites(proposals,hits,query,catalog,weights['weights'])
    else:
        scored = rerank(bench.TRAIN, catalog, query, hits, proposals, blocked)
    scored.to_parquet(out / f'{args.panel}_proposals.parquet', index=False)
    by_mid = dict(tuple(scored.groupby('molecule_id', sort=False)))
    known = dict(zip(catalog.smiles, catalog.scorer_key))
    rows = []
    for mid, t in truth.iterrows():
        frame = by_mid.get(mid)
        rank, changed = 0, False
        if frame is not None:
            original = frame.sort_values(['score','smiles'], ascending=[False, True])
            changed = original.smiles.tolist() != frame.smiles.tolist()
            unique = set()
            for s in frame.smiles:
                if s not in known:
                    known[s] = metric_key_cached(s)
                k = known[s]
                if not k or k in unique:
                    continue
                unique.add(k)
                if k == t.truth:
                    rank = len(unique)
                    break
                if len(unique) == 25:
                    break
        rows.append((mid, t.source, int(baseline[mid]), rank, changed))
    ranks = pd.DataFrame(rows, columns=['molecule_id','source','anchor','proposed','changed'])
    report = {src:bench.validation.summarize(x.anchor, x.proposed, x.changed) for src,x in ranks.groupby('source')}
    (out / f'{args.panel}_report.json').write_text(json.dumps(report, indent=2) + '\n')
    ranks.to_csv(out / f'{args.panel}_ranks.csv', index=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
