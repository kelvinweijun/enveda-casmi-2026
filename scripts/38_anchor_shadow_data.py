"""Create a labeled shadow panel for the scored CASMI pipeline and score its outputs."""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from casmi.chemistry import TEST_ADDUCTS, metric_key
from casmi.scoring_identity import scored_rank


@lru_cache(maxsize=8000)
def canonical(smiles):
    return metric_key(smiles)


def archive_selection(manifest_path, meta, train_rows):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['train_rows'] != train_rows:
        raise ValueError('Archive positions were resolved against a different training table')
    labels, structures, indices = [], {}, {}
    groups = set()
    for row in manifest['queries']:
        mid, group = row['molecule_id'], row['group']
        scans = row['scans']
        if (mid in structures or group in groups or not scans or len(set(scans)) != len(scans)
                or set(scans) & indices.keys()):
            raise ValueError('The archive manifest repeats a query, identity, or spectrum')
        verified = meta.loc[scans]
        if not (verified.identity_group.eq(group) & verified.inchikey14.eq(row['raw_key'])).all():
            raise ValueError(f'Archive positions for {mid} have different training identities')
        if set(verified.ingest_lib) != {row['source']} and row['source'] != 'multiple libraries':
            raise ValueError(f'Archive positions for {mid} have a different assay source')
        smiles = verified.normalized_smiles.iloc[0]
        truth = canonical(smiles)
        if not truth:
            raise ValueError(f'Archive label {mid} does not have a valid structure')
        labels.append((mid, truth, row['source'], group))
        structures[mid] = smiles
        indices.update(dict.fromkeys(scans, mid))
        groups.add(group)
    return labels, groups, indices, structures


def prepare(competition, identity_table, output, report, excluded_calibration_keys, n_natural, n_screen, seed,
            restrict_test_adducts=False, fixed_panel=None, archive_panel=None):
    train = pq.ParquetFile(competition / "train.parquet")
    query_schema = pq.read_schema(competition / "test.parquet").remove_metadata()
    mapping = pd.read_parquet(identity_table, columns=["inchikey14", "scorer_key", "identity_group"])
    ambiguous = mapping.groupby("inchikey14").identity_group.nunique()
    if (ambiguous > 1).any():
        raise ValueError("The identity table has inconsistent alias links")
    raw_group = mapping.drop_duplicates("inchikey14").set_index("inchikey14").identity_group
    excluded_keys = set(json.loads(excluded_calibration_keys.read_text(encoding="utf-8")))
    blocked = set(mapping.loc[mapping.inchikey14.isin(excluded_keys) | mapping.scorer_key.isin(excluded_keys),
                              "identity_group"])
    meta = train.read(columns=["inchikey14", "normalized_smiles", "ingest_lib", "adduct"]).to_pandas()
    present = meta.inchikey14.notna()
    meta["identity_group"] = meta.inchikey14.map(raw_group)
    if meta.loc[present, "identity_group"].isna().any():
        raise ValueError("Identity table is missing raw keys in this competition file")
    rng = np.random.default_rng(seed)
    desired = None
    if fixed_panel is not None:
        desired = pd.read_json(fixed_panel)
        if (desired.empty or not desired.molecule_id.is_unique or not desired.group.is_unique
                or set(desired.source) != {"enveda-np-examples", "enveda-180"}):
            raise ValueError("The fixed panel requires distinct identities from both query libraries")
        desired = desired.set_index("group")
        n_natural, n_screen = (int(desired.source.eq(s).sum()) for s in ("enveda-np-examples", "enveda-180"))
    labels = []
    used_groups = set()
    observation_ids = {}
    sources = (("enveda-np-examples", n_natural), ("enveda-180", n_screen))
    archive_structures = {}
    if archive_panel is not None:
        labels, used_groups, observation_ids, archive_structures = archive_selection(archive_panel, meta, len(meta))
        sources = ()
    for source, n in sources:
        bank = meta.loc[present & meta.normalized_smiles.notna() & meta.ingest_lib.eq(source)]
        if desired is None:
            bank = bank.loc[~bank.identity_group.isin(used_groups | blocked)]
            eligible = bank.loc[bank.adduct.isin(["[M+H]+", "[M-H]-"]), "identity_group"].unique()
            order = rng.permutation(np.sort(eligible))
        else:
            order = desired.index[desired.source.eq(source)]
            bank = bank.loc[bank.identity_group.isin(order) & bank.adduct.isin(TEST_ADDUCTS)]
        for group in order:
            rows = bank.loc[bank.identity_group.eq(group)]
            probe = (rows.loc[rows.adduct.isin(["[M+H]+", "[M-H]-"])].iloc[0] if desired is None else rows.iloc[0])
            rows = rows.loc[rows.inchikey14.eq(probe.inchikey14)]
            if restrict_test_adducts:
                rows = rows.loc[rows.adduct.isin(TEST_ADDUCTS)]
            truth = canonical(probe.normalized_smiles)
            if not truth:
                continue
            subset = rows.iloc[np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)]
            mid = f"shadow_{len(labels):04d}" if desired is None else desired.at[group,"molecule_id"]
            labels.append((mid, truth, source, int(group)))
            used_groups.add(group)
            observation_ids.update({int(i): mid for i in subset.index})
            if sum(row[2] == source for row in labels) == n:
                break
        if sum(row[2] == source for row in labels) != n:
            raise ValueError(f"Unable to sample {n} queries from {source}")
    excluded = list(raw_group.index[raw_group.isin(used_groups)])
    expected = int(meta.inchikey14.isin(excluded).sum())
    del meta
    output.mkdir(parents=True, exist_ok=True)
    held_out_batches = []
    removed = start = 0
    with pq.ParquetWriter(output / "train.parquet", train.schema_arrow, compression="zstd") as writer:
        for batch in train.iter_batches(batch_size=32768):
            idx = batch.schema.get_field_index("inchikey14")
            dropped = pc.is_in(batch.column(idx), value_set=pa.array(excluded, type=batch.column(idx).type))
            removed += int(pc.sum(dropped).as_py())
            writer.write_batch(batch.filter(pc.invert(dropped)))
            chosen = [i for i in range(len(batch)) if start + i in observation_ids]
            if chosen:
                selected = batch.take(chosen)
                fields = []
                for field in query_schema:
                    if field.name == "molecule_id":
                        value = pa.array([observation_ids[start + i] for i in chosen], type=field.type)
                    elif field.name == "spectrum_id":
                        value = pa.array([f"shadow_scan_{start + i}" for i in chosen], type=field.type)
                    elif field.name in selected.schema.names:
                        value = selected.column(field.name).cast(field.type)
                    else:
                        value = pa.nulls(len(chosen), type=field.type)
                    fields.append(value)
                held_out_batches.append(pa.RecordBatch.from_arrays(fields, schema=query_schema))
            start += len(batch)
            if start % 500_000 < len(batch):
                print(f"[shadow] streamed {start:,}/{train.metadata.num_rows:,} spectra", flush=True)
    if removed != expected or pq.ParquetFile(output / "train.parquet").metadata.num_rows != start - expected:
        raise RuntimeError("The filtered training file failed its reference purge count")
    panel = pa.Table.from_batches(held_out_batches, schema=query_schema)
    if len(panel) != len(observation_ids):
        raise RuntimeError("The test panel is missing spectra")
    pq.write_table(panel, output / "test.parquet")
    targets = pd.DataFrame(labels, columns=["molecule_id", "metric_identity", "source", "identity_group"])
    if archive_structures:
        targets['answer_smiles'] = targets.molecule_id.map(archive_structures)
    targets.to_csv(output / "labels.csv", index=False)
    targets[["molecule_id"]].assign(smiles="CCO").to_csv(output / "sample_submission.csv", index=False)
    report.write_text(json.dumps({
        "seed": seed if fixed_panel is None and archive_panel is None else None,
        "fixed_panel": fixed_panel is not None, "queries_by_source": targets.source.value_counts().to_dict(),
        "archived_scans": archive_panel is not None,
        "query_spectra": len(panel), "purged_raw_keys": len(excluded), "purged_reference_spectra": removed,
        "adduct_counts": panel.column("adduct").to_pandas().value_counts().to_dict(),
        "excluded_calibration_identity_groups": len(blocked),
        "train_remaining": start - removed, "reference_purge": "all alias-linked spectra from official train",
        "pretrained_and_external_reference_exposure": "unverified",
    }, indent=2) + "\n", encoding="utf-8")


def score(labels, out, variants):
    frame = pd.read_csv(labels, dtype=str)
    names = []
    for item in variants:
        name, path = item.split("=", 1)
        predicted = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not predicted.molecule_id.is_unique or set(predicted.molecule_id) != set(frame.molecule_id):
            raise ValueError(f"{name} does not cover the full shadow panel")
        answer = dict(predicted.itertuples(index=False, name=None))
        ranks = []
        if 'answer_smiles' in frame:
            for mid, truth in frame[['molecule_id', 'answer_smiles']].itertuples(index=False, name=None):
                rank = scored_rank(answer[mid].split(';'), truth)
                ranks.append(rank if rank <= 25 else 0)
        else:
            for mid, truth in frame[["molecule_id", "metric_identity"]].itertuples(index=False, name=None):
                keys = [canonical(s) for s in answer[mid].split(";")[:25]]
                ranks.append(keys.index(truth) + 1 if truth in keys else 0)
        frame[f"{name}_rank"] = ranks
        frame[f"{name}_rr"] = [1 / rank if rank else 0.0 for rank in ranks]
        names.append(name)
    rng = np.random.default_rng(261119)
    result = {}
    for label, rows in [("all", frame), *frame.groupby("source")]:
        draws = rng.integers(len(rows), size=(5000, len(rows)))
        result[label] = {}
        for name in names:
            rank = rows[f"{name}_rank"]
            rr = rows[f"{name}_rr"]
            delta = (rr - rows["anchor_rr"]).to_numpy()
            result[label][name] = {
                "molecules": len(rows), "mrr25": float(rr.mean()), "top1": float(rank.eq(1).mean()),
                "recall25": float(rank.gt(0).mean()), "delta": float(delta.mean()),
                "paired_ci95": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum()),
            }
    out.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["metric_identity", "identity_group", 'answer_smiles'], errors='ignore').to_csv(
        out / "shadow_query_ranks.csv", index=False)
    (out / "shadow_score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    build = cmd.add_parser("prepare")
    for name in ("competition", "identity-table", "output", "report", "excluded-calibration-keys"):
        build.add_argument("--" + name, required=True, type=Path)
    build.add_argument("--n-natural", type=int, default=64)
    build.add_argument("--n-screen", type=int, default=32)
    build.add_argument("--seed", type=int, default=261119)
    build.add_argument("--restrict-test-adducts", action="store_true")
    panels = build.add_mutually_exclusive_group()
    panels.add_argument("--fixed-panel", type=Path)
    panels.add_argument('--archive-panel', type=Path)
    check = cmd.add_parser("score")
    check.add_argument("--labels", required=True, type=Path)
    check.add_argument("--out", required=True, type=Path)
    check.add_argument("variants", nargs="+")
    args = vars(parser.parse_args())
    command = args.pop("command")
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected official RDKit 2026.03.3, got {rdBase.rdkitVersion}")
    {"prepare": prepare, "score": score}[command](**args)


if __name__ == "__main__":
    main()
