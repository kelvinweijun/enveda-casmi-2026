"""Compare direct-library policies on the saved anchor under two reference-availability regimes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger, rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import metric_key_cached
from casmi.reference_consensus import apply_policy, scan_library


def recover_labels(train, query, groups):
    # Only evaluation uses this known mapping from the shadow builder. The search uses just spectral inputs.
    row_to_mid = {int(r.spectrum_id.removeprefix("shadow_scan_")): (r.molecule_id, r.precursor_mz)
                  for r in query.itertuples(index=False)}
    if len(row_to_mid) != len(query):
        raise ValueError("Expected unique row ids from the shadow builder")
    targets = {}
    start = checked = 0
    columns = ["inchikey14", "normalized_smiles", "ingest_lib", "precursor_mz"]
    for batch in pq.ParquetFile(train).iter_batches(batch_size=32768, columns=columns, use_threads=False):
        selected = [i for i in row_to_mid if start <= i < start + len(batch)]
        if selected:
            subset = batch.take([i - start for i in selected]).to_pandas()
            for idx, ref in zip(selected, subset.itertuples(index=False)):
                mid, measured = row_to_mid[idx]
                if abs(measured - ref.precursor_mz) > 1e-8:
                    raise RuntimeError("Shadow row mapping differs from this training file")
                key = metric_key_cached(ref.normalized_smiles)
                if not key:
                    raise RuntimeError("Invalid truth structure in shadow panel")
                target = (key, int(groups.at[ref.inchikey14]), ref.ingest_lib)
                if target != targets.setdefault(mid, target):
                    raise RuntimeError("A shadow molecule maps to multiple labels")
                checked += 1
        start += len(batch)
    if checked != len(query):
        raise ValueError("Could not resolve every shadow spectrum")
    return targets


def ranks(frame, truth, known_keys):
    result = {}
    for mid, smiles in frame[["molecule_id", "smiles"]].itertuples(index=False, name=None):
        result[mid] = 0
        for i, s in enumerate(smiles.split(";")[:25], 1):
            if (known_keys.get(s) or metric_key_cached(s)) == truth[mid][0]:
                result[mid] = i
                break
    return pd.Series(result, dtype='int64')


def summarize(original, proposed, changed):
    before = 1 / original.replace(0, np.inf)
    after = 1 / proposed.replace(0, np.inf)
    d = (after - before).to_numpy()
    rng = np.random.default_rng(20261120)
    ci = np.quantile(d[rng.integers(len(d), size=(5000, len(d)))].mean(axis=1), [.025, .975])
    return dict(n=len(d), changed=int(changed.sum()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                anchor_mrr=float(before.mean()), mrr=float(after.mean()), delta=float(d.mean()),
                paired_ci95=ci.tolist(), top1=float((proposed == 1).mean()), recall25=float((proposed > 0).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "tools/_compdl/train.parquet")
    parser.add_argument("--groups", type=Path, default=ROOT / "tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet")
    parser.add_argument("--shadow", type=Path, default=ROOT / "anchor_control_results/shadow")
    parser.add_argument("--out", type=Path, default=ROOT / "anchor_control_results/source_retrieval")
    parser.add_argument("--matches", type=Path, help="Explicitly replay scan pairs already exported for this same shadow run")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    args.out.mkdir(parents=True, exist_ok=True)
    query = pd.read_parquet(args.shadow / "effective_query_spectra.parquet")
    anchor = pd.read_csv(args.shadow / "shadow_anchor.csv", dtype=str, keep_default_na=False)
    evidence = pd.read_parquet(args.shadow / "frozen_candidate_evidence.parquet")
    known_keys = dict(evidence[["smiles", "metric_key"]].itertuples(index=False, name=None))
    library_max = evidence.groupby("molecule_id").library_max.max().to_dict()
    published = pd.read_csv(args.shadow / "shadow_query_ranks.csv").set_index("molecule_id")
    id_table = pd.read_parquet(args.groups, columns=["inchikey14", "identity_group"]).drop_duplicates()
    groups = id_table.set_index("inchikey14").identity_group
    if not groups.index.is_unique or not anchor.molecule_id.is_unique or set(query.molecule_id) != set(anchor.molecule_id):
        raise ValueError("Inconsistent identity table or panel coverage")

    held_sources = ("enveda-180", "enveda-np-examples")
    if args.matches:
        pairs = pd.read_parquet(args.matches)
        scan_owners = query.drop_duplicates('spectrum_id').set_index('spectrum_id').molecule_id
        if (pairs.source.isin(held_sources).any() or not pairs.scan.map(scan_owners).eq(pairs.molecule_id).all()):
            raise ValueError('Imported matches disagree with the shadow queries or reference-source exclusion')
        stats = {'replayed_file': args.matches.name, 'qualifying_scan_pairs': len(pairs)}
    else:
        pairs, stats = scan_library(args.train, query, exclude_sources=held_sources, exclude_copies=True)
        pairs.to_parquet(args.out / "candidate_matches.parquet", index=False)
    print(f"Searched {stats}, retained {len(pairs)} qualifying scan pairs", flush=True)
    truth = recover_labels(args.train, query, groups)
    baseline = ranks(anchor, truth, known_keys).reindex(published.index)
    if not baseline.equals(published.anchor_rank) or set(published.index) != set(truth):
        raise RuntimeError("Local reference replay failed to reproduce Kaggle's per-query baseline ranks")
    blocked = {t[1] for t in truth.values()}
    alias = pairs.raw_key.map(groups)
    if alias.isna().any():
        raise RuntimeError("Training references missing from the alias table")
    if set(v[2] for v in truth.values()) != set(held_sources):
        raise RuntimeError("Query panel has an unexpected source")
    table = published[["source", "anchor_rank"]].copy()
    report = dict(rdkit=rdBase.rdkitVersion, held_sources=held_sources, matched_kaggle_ranks=len(baseline),
                  scanned=stats, excluded_identity_groups=len(blocked), results={})
    for regime, data in (("outside_query_sources", pairs), ("without_panel_identities", pairs.loc[~alias.isin(blocked)])):
        report["results"][regime] = {}
        for policy in ("team_cosine", "entropy_consensus", "cross_adduct", "entropy_rank2"):
            proposed, events = apply_policy(anchor, data, library_max, policy, known_keys)
            new_rank = ranks(proposed, truth, known_keys).reindex(published.index)
            changed = pd.Series(published.index.isin([r["molecule_id"] for r in events]), index=published.index)
            table[f"{regime}_{policy}_rank"] = new_rank
            table[f"{regime}_{policy}_changed"] = changed
            summary = {"all": summarize(baseline, new_rank, changed)}
            for source, rows in published.groupby("source"):
                ix = rows.index
                summary[source] = summarize(baseline[ix], new_rank[ix], changed[ix])
            report["results"][regime][policy] = summary
            print(regime, policy, json.dumps(summary["all"]), flush=True)
    table.to_csv(args.out / "paired_ranks.csv")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
