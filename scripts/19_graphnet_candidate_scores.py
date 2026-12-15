"""Train seed-ensemble graph rankers and score frozen submission candidates.

This is designed to run inside the official offline Kaggle submission kernel.
It trains only from the competition train.parquet and never reads labels from
the hidden test. Candidate lists and query spectra come from the same baseline
run. No checkpoint is written; each model is trained in the submission run.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem


def _configure(root: Path, args):
    sys.path.insert(0, str(root))
    # Avoid importing the repository's broad convenience exports (including
    # candidate-search dependencies) in this focused training subprocess.
    import types
    if "casmi" not in sys.modules:
        package = types.ModuleType("casmi")
        package.__path__ = [str(root / "casmi")]
        sys.modules["casmi"] = package
    from casmi.config import load_config

    config_file = root / "configs" / "default.yaml"
    cfg = load_config(str(config_file), {
        "paths.working": str(Path(args.out).resolve().parent),
        "paths.artifacts": str(Path(args.out).resolve().parent),
        "seed": args.seeds[0], "num_threads": args.threads,
        "fpnet.max_train_spectra": args.max_train_spectra,
        "fpnet.epochs": args.epochs, "fpnet.d_model": args.d_model,
        "fpnet.layers": args.layers, "fpnet.heads": args.heads,
        "fpnet.batch_size": args.batch_size, "fpnet.max_peaks": args.max_peaks,
        "fpnet.lr": 1e-4,
    })
    return cfg


def _load_training_data(train_path: str, max_rows: int, seeds: list[int], threads: int):
    from casmi.fpnet import fingerprint_packed

    # Use the stored first InChIKey block for training identity and formula
    # groups. The official candidate-generation pipeline owns metric-key
    # canonicalisation; recomputing it over 2.5M rows here would waste runtime.
    structures = pq.read_table(train_path, columns=[
        "inchikey14", "normalized_smiles", "molecular_formula"]).to_pandas()
    structures = structures.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")
    structures = structures.reset_index(drop=True)
    structures["key"] = structures.inchikey14.astype(str)
    smiles_by_key = dict(zip(structures.key.astype(str),
                             structures.normalized_smiles.fillna("").astype(str)))
    formula_by_key = dict(zip(structures.key.astype(str),
                              structures.molecular_formula.fillna("").astype(str)))
    formula_groups: dict[str, list[str]] = {}
    for key, formula in formula_by_key.items():
        if key and formula and smiles_by_key.get(key):
            formula_groups.setdefault(formula, []).append(key)
    formula_groups = {f: sorted(set(keys)) for f, keys in formula_groups.items()}

    columns = ["inchikey14", "precursor_mz", "adduct", "instrument_type",
               "ionization_mode", "collision_energy_ev"]
    meta = pq.read_table(train_path, columns=columns).to_pandas()
    meta["row_pos"] = np.arange(len(meta), dtype=np.int64)
    meta = meta.dropna(subset=["inchikey14"])
    meta["key"] = meta.inchikey14.astype(str)

    sampled: dict[int, list[dict]] = {}
    selected: set[int] = set()
    for seed in seeds:
        rows = meta.sample(n=min(max_rows, len(meta)), random_state=int(seed))
        records = rows.to_dict("records")
        sampled[seed] = records
        selected.update(int(r["row_pos"]) for r in records)
    del meta

    peaks: dict[int, tuple] = {}
    parquet = pq.ParquetFile(train_path)
    start = 0
    for batch in parquet.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"],
                                      batch_size=32768):
        table = batch.to_pandas()
        mzs = table.ms2_mzs.to_numpy()
        intensities = table.ms2_normalized_intensities.to_numpy()
        for i in range(len(table)):
            pos = start + i
            if pos in selected:
                peaks[pos] = (mzs[i], intensities[i])
        start += len(table)
        if start % 500000 < 32768:
            print(f"[graph] streamed {start:,}/{parquet.metadata.num_rows:,} spectra", flush=True)

    records_by_seed: dict[int, list[dict]] = {}
    for seed, rows in sampled.items():
        records_by_seed[seed] = [
            {**r, "key": str(r["key"]),
             "ms2_mzs": peaks[int(r["row_pos"])][0],
             "ms2_normalized_intensities": peaks[int(r["row_pos"])][1]}
            for r in rows if int(r["row_pos"]) in peaks
        ]
        print(f"[graph] seed {seed}: {len(records_by_seed[seed]):,} spectra / "
              f"{len({r['key'] for r in records_by_seed[seed]}):,} identities", flush=True)

    all_keys = sorted({r["key"] for rows in records_by_seed.values() for r in rows})
    packed = fingerprint_packed([smiles_by_key[k] for k in all_keys], 2048, workers=threads)
    fp_by_key = {k: p for k, p in zip(all_keys, packed) if p is not None}
    del peaks, sampled, packed
    gc.collect()
    return structures, records_by_seed, smiles_by_key, formula_by_key, formula_groups, fp_by_key


def _move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _train_one(seed: int, rows: list[dict], cfg, smiles_by_key, formula_by_key,
               formula_groups, fp_by_key, graph_cache, args, device):
    from casmi.fpnet import _collate
    from casmi.graphnet import collate_graphs, make_pair_model

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_pair_model(cfg, hidden=args.hidden, graph_layers=args.graph_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(rows) / args.batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps * args.epochs)
    rng = np.random.default_rng(seed)

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(rows))
        losses, pair_losses, bce_losses = [], [], []
        for start in range(0, len(order), args.batch_size):
            batch_rows = [rows[int(i)] for i in order[start:start + args.batch_size]]
            targets = [fp_by_key.get(r["key"]) for r in batch_rows]
            keep = [i for i, fp in enumerate(targets) if fp is not None]
            batch_rows = [batch_rows[i] for i in keep]
            targets = [targets[i] for i in keep]
            if not batch_rows:
                continue
            target_bits = np.stack([np.unpackbits(x, count=cfg.fpnet.nbits).astype(np.float32)
                                    for x in targets])
            batch = _move(_collate(batch_rows, target_bits, cfg), device)
            features = model.spectrum.encode(batch["mz"], batch["inten"], batch["pad"],
                                             batch["prec"], batch["adduct"], batch["instr"],
                                             batch["ce"], batch["mode"])
            query = F.normalize(model.sproj(features), dim=-1)
            bce = F.binary_cross_entropy_with_logits(model.spectrum.head(features), batch["target"])

            pools, graph_keys = [], []
            for row in batch_rows:
                formula = str(formula_by_key.get(row["key"], ""))
                choices = [k for k in formula_groups.get(formula, ()) if k != row["key"]]
                n = min(len(choices), args.negative_pool)
                chosen = rng.choice(choices, size=n, replace=False).tolist() if n else []
                pools.append(chosen)
                graph_keys.append(row["key"])
                graph_keys.extend(chosen)

            keys, graph_batch = collate_graphs(graph_keys, smiles_by_key, graph_cache, device)
            losses_pair = []
            if graph_batch is not None:
                x, edge, bond, batch_index, n_graphs = graph_batch
                graph_emb = model.graph(x, edge, bond, batch_index, n_graphs)
                key_to_index = {k: i for i, k in enumerate(keys)}
                for i, (row, pool) in enumerate(zip(batch_rows, pools)):
                    pos = key_to_index.get(row["key"])
                    neg = [key_to_index[k] for k in pool if k in key_to_index]
                    if pos is None or not neg:
                        continue
                    with torch.no_grad():
                        neg_scores = graph_emb[neg] @ query[i]
                        hk = min(args.hard_k, len(neg))
                        hard = torch.topk(neg_scores, k=hk).indices.tolist()
                        remaining = [j for j in range(len(neg)) if j not in set(hard)]
                        rk = min(args.random_k, len(remaining))
                        random_ix = rng.choice(remaining, size=rk, replace=False).tolist() if rk else []
                        chosen_ix = hard + random_ix
                    chosen = [neg[j] for j in chosen_ix]
                    if not chosen:
                        chosen = [neg[int(torch.argmax(neg_scores).item())]]
                    scores = torch.cat([graph_emb[pos:pos + 1] @ query[i],
                                        graph_emb[chosen] @ query[i]], dim=0) / args.temperature
                    losses_pair.append(F.cross_entropy(
                        scores.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device)))
            pair = torch.stack(losses_pair).mean() if losses_pair else torch.zeros((), device=device)
            loss = pair + args.fp_aux_weight * bce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            pair_losses.append(float(pair.detach()))
            bce_losses.append(float(bce.detach()))
            if (start // args.batch_size + 1) % 100 == 0:
                print(f"[graph] seed={seed} epoch={epoch+1} "
                      f"batch={start//args.batch_size+1}/{steps} "
                      f"loss={np.mean(losses[-100:]):.4f}", flush=True)
        print(f"[graph] seed={seed} epoch={epoch+1}/{args.epochs} "
              f"loss={np.mean(losses):.4f} listwise={np.mean(pair_losses):.4f} "
              f"fp_bce={np.mean(bce_losses):.4f}", flush=True)
    model.eval()
    return model


def _canonical_graph_key(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


@torch.inference_mode()
def _score_seed(model, candidate_frame, query_frame, smiles_by_candidate, cfg,
                graph_cache, device):
    from casmi.fpnet import _collate
    from casmi.graphnet import collate_graphs

    q_by_mid: dict[str, list[np.ndarray]] = {}
    query_frame = query_frame.copy()
    query_frame["molecule_id"] = query_frame.molecule_id.astype(str)
    for mid, group in query_frame.groupby("molecule_id", sort=False):
        rows = group.to_dict("records")
        for start in range(0, len(rows), 64):
            batch = _move(_collate(rows[start:start + 64], None, cfg), device)
            emb = model.embed_spectrum(batch).detach().cpu().numpy()
            q_by_mid.setdefault(str(mid), []).extend(emb)
    query = {mid: np.mean(values, axis=0) for mid, values in q_by_mid.items()}

    keys = sorted({k for mid, group in candidate_frame.groupby("molecule_id", sort=False)
                   if mid in query
                   for k in group["_graph_key"].dropna().astype(str)})
    graph_embeddings = {}
    for start in range(0, len(keys), 1024):
        batch_keys, batch = collate_graphs(keys[start:start + 1024], smiles_by_candidate,
                                           graph_cache, device)
        if batch is None:
            continue
        x, edge, bond, batch_index, n_graphs = batch
        emb = model.graph(x, edge, bond, batch_index, n_graphs).detach().cpu().numpy()
        graph_embeddings.update({k: v for k, v in zip(batch_keys, emb)})

    result: dict[int, float] = {}
    for mid, group in candidate_frame.groupby("molecule_id", sort=False):
        if str(mid) not in query:
            continue
        q = query[str(mid)]
        for index, row in group.iterrows():
            key = row["_graph_key"]
            result[int(index)] = (float(np.dot(q, graph_embeddings[str(key)]))
                                  if pd.notna(key) and str(key) in graph_embeddings else -1.0)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--train", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-train-spectra", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-peaks", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--graph-layers", type=int, default=3)
    parser.add_argument("--negative-pool", type=int, default=16)
    parser.add_argument("--hard-k", type=int, default=6)
    parser.add_argument("--random-k", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--fp-aux-weight", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", default="2026,2027,3041")
    args = parser.parse_args()
    args.seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if not args.seeds:
        raise ValueError("At least one seed is required")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for graph candidate scoring")
    cfg = _configure(Path(args.source_root).resolve(), args)
    torch.set_num_threads(args.threads)
    device = "cuda"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (structures, records_by_seed, smiles_by_key, formula_by_key,
     formula_groups, fp_by_key) = _load_training_data(
        args.train, args.max_train_spectra, args.seeds, args.threads)
    print(f"[graph] structure rows={len(structures):,}; metric keys={structures.key.nunique():,}; "
          f"training sample per seed={args.max_train_spectra:,}; seeds={args.seeds}", flush=True)

    candidates = pd.read_parquet(args.evidence).reset_index(drop=True)
    queries = pd.read_parquet(args.queries)
    candidates["molecule_id"] = candidates.molecule_id.astype(str)
    candidates["_graph_key"] = candidates.smiles.map(_canonical_graph_key)
    smiles_by_candidate = {}
    for key, smiles in zip(candidates["_graph_key"], candidates.smiles.astype(str)):
        if key:
            smiles_by_candidate[str(key)] = smiles
    graph_cache: dict[str, object] = {}
    seed_scores: dict[int, dict[int, float]] = {}
    for seed in args.seeds:
        model = _train_one(seed, records_by_seed[seed], cfg, smiles_by_key,
                           formula_by_key, formula_groups, fp_by_key,
                           graph_cache, args, device)
        seed_scores[seed] = _score_seed(model, candidates, queries,
                                        smiles_by_candidate, cfg, graph_cache, device)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[graph] scored seed {seed}: {len(seed_scores[seed]):,} candidate rows", flush=True)

    candidates["graph_score"] = 0.0
    candidates["graph_ok"] = False
    for mid, group in candidates.groupby("molecule_id", sort=False):
        ix = group.index.to_numpy()
        seed_ranks = []
        for seed in args.seeds:
            vals = np.asarray([seed_scores[seed].get(int(i), -1.0) for i in ix])
            order = np.argsort(-vals, kind="stable")
            ranks = np.empty(len(ix), dtype=np.int64)
            ranks[order] = np.arange(1, len(ix) + 1)
            seed_ranks.append(1.0 / (1.0 + ranks))
        fused = np.mean(seed_ranks, axis=0)
        candidates.loc[ix, "graph_score"] = fused
        active = str(mid) in set(queries.molecule_id.astype(str)) and len(seed_ranks) > 0
        candidates.loc[ix, "graph_ok"] = active
        order = np.argsort(-fused, kind="stable")
        ranks = np.empty(len(ix), dtype=np.int64)
        ranks[order] = np.arange(1, len(ix) + 1)
        candidates.loc[ix, "graph_rank"] = ranks
    candidates = candidates.drop(columns=["_graph_key"])
    candidates.to_parquet(out, index=False)
    report = {
        "method": "three-seed spectrum-transformer + molecular-graph rank ensemble",
        "seeds": args.seeds, "max_train_spectra_per_seed": args.max_train_spectra,
        "epochs": args.epochs, "d_model": args.d_model, "layers": args.layers,
        "graph_layers": args.graph_layers, "negative_pool": args.negative_pool,
        "candidate_rows": len(candidates),
        "molecules": int(candidates.molecule_id.nunique()),
        "processed_molecules": int(candidates.groupby("molecule_id").graph_ok.first().sum()),
        "graph_rank1_rows": int((candidates.graph_rank == 1).sum()),
        "checkpoint_saved": False,
    }
    report_path = out.with_suffix(out.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[graph] result " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
