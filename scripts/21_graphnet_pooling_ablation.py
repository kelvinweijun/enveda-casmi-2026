"""CPU re-score a saved graph checkpoint with multi-spectrum pooling ablations.

This is an exploratory, source-held-out validation experiment. It reproduces
the seed-2027 formula-panel rank from the saved checkpoint, then tests whether
robust pooling across a molecule's spectra and the model's auxiliary Morgan
head provide complementary ranking signal. It never reads hidden labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casmi.config import load_config
from casmi.fpnet import _collate, build_model, fingerprint_packed
from casmi.graphnet import collate_graphs, make_pair_model


def _move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def _validation_records(train_path: Path, structures: pd.DataFrame,
                        holdout: str, max_spectra: int):
    meta = pq.read_table(train_path, columns=[
        "inchikey14", "precursor_mz", "adduct", "instrument_type",
        "ionization_mode", "collision_energy_ev", "ingest_lib",
    ]).to_pandas()
    meta["row_pos"] = np.arange(len(meta), dtype=np.int64)
    ik_to_key = dict(zip(structures.inchikey14.astype(str), structures.key.astype(str)))
    meta["key"] = meta.inchikey14.map(ik_to_key)
    meta = meta.dropna(subset=["key"])
    hold = meta[meta.ingest_lib == holdout]
    val_keys = set(hold.key.astype(str).unique())
    if not val_keys:
        raise ValueError(f"No identities in source holdout {holdout!r}")
    rows = (hold.groupby("key", sort=False, group_keys=False)
            .head(max_spectra).copy())
    selected = set(rows.row_pos.astype(int))
    peaks = {}
    parquet = pq.ParquetFile(train_path)
    start = 0
    for batch in parquet.iter_batches(
            columns=["ms2_mzs", "ms2_normalized_intensities"], batch_size=32768):
        table = batch.to_pandas()
        mzs, intensities = table.ms2_mzs.to_numpy(), table.ms2_normalized_intensities.to_numpy()
        for i in range(len(table)):
            pos = start + i
            if pos in selected:
                peaks[pos] = (mzs[i], intensities[i])
        start += len(table)
        if start % 500000 < 32768:
            print(f"[data] streamed {start:,}/{parquet.metadata.num_rows:,}", flush=True)
    records = []
    for row in rows.to_dict("records"):
        pos = int(row["row_pos"])
        if pos in peaks:
            row["key"] = str(row["key"])
            row["ms2_mzs"], row["ms2_normalized_intensities"] = peaks[pos]
            records.append(row)
    return records, val_keys


def _rank(scores: np.ndarray, positive_index: int) -> int:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return int(np.flatnonzero(order == positive_index)[0] + 1)


def _metric(ranks):
    values = np.asarray(list(ranks.values()), dtype=np.int64)
    return {
        "molecules": int(values.size),
        "mrr": float(np.mean(1.0 / values)) if values.size else 0.0,
        "top1": float(np.mean(values == 1)) if values.size else 0.0,
        "hit25": float(np.mean(values <= 25)) if values.size else 0.0,
        "median_rank": float(np.median(values)) if values.size else 0.0,
        "ranks_by_key": {str(k): int(v) for k, v in ranks.items()},
    }


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "train.parquet")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "pulled_graphnet_seed27/graphnet-results/spectrum_graph_ranker.pt")
    ap.add_argument("--baseline-checkpoint", type=Path, default=ROOT / "pulled_matched_fpnet/matched-fpnet-results/matched_hard_fpnet.pt")
    ap.add_argument("--structures", type=Path, default=ROOT / "pulled_graphnet_seed27/graphnet-results/structures.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "graphnet_pooling_ablation_seed2027.json")
    ap.add_argument("--holdout", default="enveda-np-examples")
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    c = checkpoint["config"]
    structures = pd.read_parquet(args.structures)
    smiles_by_key = dict(zip(structures.key.astype(str),
                             structures.normalized_smiles.fillna("").astype(str)))
    formula_by_key = dict(zip(structures.key.astype(str),
                              structures.molecular_formula.fillna("").astype(str)))
    formula_groups = {}
    for key, formula in formula_by_key.items():
        if key and formula and smiles_by_key.get(key):
            formula_groups.setdefault(formula, []).append(key)
    formula_groups = {f: sorted(set(keys)) for f, keys in formula_groups.items()}

    records, val_keys = _validation_records(
        args.train, structures, args.holdout, args.max_spectra)
    print(f"[data] {len(records):,} validation spectra / {len(val_keys):,} identities", flush=True)

    cfg = load_config(None, {
        "paths.train": str(args.train), "paths.working": str(args.out.parent),
        "paths.artifacts": str(args.out.parent), "seed": int(c["seed"]),
        "num_threads": args.threads, "fpnet.max_train_spectra": int(c["max_train_spectra"]),
        "fpnet.epochs": int(c["epochs"]), "fpnet.d_model": int(c["d_model"]),
        "fpnet.layers": int(c["layers"]), "fpnet.heads": int(c["heads"]),
        "fpnet.batch_size": int(c["batch_size"]), "fpnet.max_peaks": int(c["max_peaks"]),
        "fpnet.lr": 1e-4,
    })
    model = make_pair_model(cfg, hidden=int(c["hidden"]),
                            graph_layers=int(c["graph_layers"])).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    baseline_blob = torch.load(args.baseline_checkpoint, map_location=device, weights_only=False)
    baseline_model = build_model(cfg).to(device)
    baseline_model.load_state_dict(baseline_blob["model"], strict=True)
    baseline_model.eval()

    row_embeddings, row_fp_logits, baseline_fp_logits = [], [], []
    batch_size = 128
    for start in range(0, len(records), batch_size):
        batch = _move(_collate(records[start:start + batch_size], None, cfg), device)
        feat = model.spectrum.encode(batch["mz"], batch["inten"], batch["pad"],
                                     batch["prec"], batch["adduct"], batch["instr"],
                                     batch["ce"], batch["mode"])
        row_embeddings.append(F.normalize(model.sproj(feat), dim=-1).cpu().numpy())
        row_fp_logits.append(model.spectrum.head(feat).cpu().numpy())
        baseline_fp_logits.append(baseline_model(
            batch["mz"], batch["inten"], batch["pad"], batch["prec"],
            batch["adduct"], batch["instr"], batch["ce"], batch["mode"]).cpu().numpy())
    q_rows = np.concatenate(row_embeddings).astype(np.float32)
    fp_rows = np.concatenate(row_fp_logits).astype(np.float32)
    baseline_fp_rows = np.concatenate(baseline_fp_logits).astype(np.float32)
    rows_by_key = {}
    for i, row in enumerate(records):
        rows_by_key.setdefault(str(row["key"]), []).append(i)

    formulas = sorted({formula_by_key.get(k, "") for k in val_keys if formula_by_key.get(k, "")})
    candidate_keys = sorted({k for f in formulas for k in formula_groups.get(f, ())})
    print(f"[data] {len(candidate_keys):,} exact-formula candidates across {len(formulas):,} formulas", flush=True)
    graph_cache = {}
    graph_embeddings = {}
    for start in range(0, len(candidate_keys), 1024):
        keys, batch = collate_graphs(candidate_keys[start:start + 1024],
                                     smiles_by_key, graph_cache, device)
        if batch is None:
            continue
        x, edge, bond, batch_index, n_graphs = batch
        embeddings = model.graph(x, edge, bond, batch_index, n_graphs).cpu().numpy()
        graph_embeddings.update({k: v for k, v in zip(keys, embeddings)})
        if start and start % 10240 == 0:
            print(f"[graph] {min(start + 1024, len(candidate_keys)):,}/{len(candidate_keys):,}", flush=True)

    packed = fingerprint_packed([smiles_by_key[k] for k in candidate_keys], 2048, workers=1)
    candidate_bits = {k: np.unpackbits(bits, count=2048).astype(np.float32)
                      for k, bits in zip(candidate_keys, packed) if bits is not None}

    methods = ["graph_mean", "graph_median", "graph_max", "graph_top2_mean",
               "graph_lme_0.05", "graph_lme_0.10", "graph_lme_0.20",
               "graph_aux_fp_mean", "baseline_fpnet_mean"]
    ranks = {name: {} for name in methods}
    fusion_ranks = {w: {} for w in (0.10, 0.25, 0.50, 1.00, 2.00)}
    baseline_keys = set(map(str, baseline_blob["formula_report"]["ranks_by_key"]))
    for key in sorted(val_keys & set(rows_by_key)):
        formula = formula_by_key.get(key, "")
        candidates = [k for k in formula_groups.get(formula, ())
                      if k in graph_embeddings and k in candidate_bits]
        if key not in candidates:
            continue
        pos = candidates.index(key)
        ix = np.asarray(rows_by_key[key], dtype=np.int64)
        q = q_rows[ix]
        gmat = np.stack([graph_embeddings[k] for k in candidates]).astype(np.float32)
        bmat = np.stack([candidate_bits[k] for k in candidates]).astype(np.float32)
        gs = q @ gmat.T
        fs = fp_rows[ix] @ bmat.T
        bfs = baseline_fp_rows[ix] @ bmat.T
        aggregate = {
            "graph_mean": gs.mean(axis=0),
            "graph_median": np.median(gs, axis=0),
            "graph_max": gs.max(axis=0),
            "graph_top2_mean": np.sort(gs, axis=0)[-min(2, len(ix)):].mean(axis=0),
            "graph_lme_0.05": 0.05 * (np.logaddexp.reduce(gs / 0.05, axis=0) - np.log(len(ix))),
            "graph_lme_0.10": 0.10 * (np.logaddexp.reduce(gs / 0.10, axis=0) - np.log(len(ix))),
            "graph_lme_0.20": 0.20 * (np.logaddexp.reduce(gs / 0.20, axis=0) - np.log(len(ix))),
            "graph_aux_fp_mean": fs.mean(axis=0),
            "baseline_fpnet_mean": bfs.mean(axis=0),
        }
        for name, scores in aggregate.items():
            ranks[name][key] = _rank(scores, pos)
        gr = np.empty(len(candidates), dtype=np.int64)
        fr = np.empty(len(candidates), dtype=np.int64)
        gr[np.argsort(-aggregate["graph_mean"], kind="stable")] = np.arange(1, len(candidates) + 1)
        fr[np.argsort(-aggregate["baseline_fpnet_mean"], kind="stable")] = np.arange(1, len(candidates) + 1)
        for weight, out in fusion_ranks.items():
            # Rank fusion is robust to score-scale differences between heads.
            if key in baseline_keys:
                out[key] = _rank(1.0 / (3.0 + gr) + weight / (3.0 + fr), pos)

    result = {
        "experiment": "saved seed-2027 graph checkpoint; spectrum pooling and auxiliary-head rank fusion",
        "source_holdout": args.holdout,
        "checkpoint": str(args.checkpoint),
        "structures": len(structures),
        "validation_spectra": len(records),
        "candidate_structures": len(candidate_keys),
        "pooling": {k: _metric(v) for k, v in ranks.items()},
        "rank_fusion_graph_mean_matched_fpnet": {str(w): _metric(v) for w, v in fusion_ranks.items()},
        "reference_graph_mean_mrr": float(checkpoint["validation"]["formula_mrr"]),
        "rdkit_version_local": __import__("rdkit").__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "reference_graph_mean_mrr": result["reference_graph_mean_mrr"],
        "pooling": {k: {m: v[m] for m in ("molecules", "mrr", "top1", "hit25")}
                    for k, v in result["pooling"].items()},
        "fusion": {k: {m: v[m] for m in ("molecules", "mrr", "top1", "hit25")}
                   for k, v in result["rank_fusion_graph_mean_matched_fpnet"].items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
