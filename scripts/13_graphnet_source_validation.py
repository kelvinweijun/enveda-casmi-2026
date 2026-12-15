"""Train and evaluate a direct spectrum--molecular-graph contrastive ranker."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from rdkit import rdBase

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
sys.path.insert(0, _root)

from casmi.config import load_config
from casmi.fpnet import _collate, fingerprint_packed
from casmi.graphnet import collate_graphs, make_pair_model
from casmi.library import structure_table


def _records(train_path, structures, source_holdout, max_train, max_val, seed, threads, out_dir):
    meta = pq.read_table(train_path, columns=[
        "inchikey14", "precursor_mz", "adduct", "instrument_type",
        "ionization_mode", "collision_energy_ev", "ingest_lib",
    ]).to_pandas()
    meta["row_pos"] = np.arange(len(meta), dtype=np.int64)
    ik_to_key = dict(zip(structures.inchikey14, structures.key))
    meta["key"] = meta.inchikey14.map(ik_to_key)
    meta = meta.dropna(subset=["key"])
    val_keys = set(meta.loc[meta.ingest_lib == source_holdout, "key"].astype(str).unique())
    if not val_keys:
        raise ValueError(f"no identities found for source holdout {source_holdout!r}")
    train_rows = meta[~meta.key.isin(val_keys)]
    if len(train_rows) > max_train:
        train_rows = train_rows.sample(n=max_train, random_state=seed)
    val_rows = (meta[meta.key.isin(val_keys) & (meta.ingest_lib == source_holdout)]
                .groupby("key", sort=False, group_keys=False).head(max_val))
    selected = set(train_rows.row_pos.astype(int)) | set(val_rows.row_pos.astype(int))
    print(f"[data] train {len(train_rows):,} spectra / {train_rows.key.nunique():,} identities; "
          f"validation {len(val_rows):,} spectra / {val_rows.key.nunique():,} identities", flush=True)

    peaks = {}
    pf = pq.ParquetFile(train_path)
    start = 0
    for batch in pf.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"], batch_size=32768):
        table = batch.to_pandas()
        mz = table.ms2_mzs.to_numpy()
        it = table.ms2_normalized_intensities.to_numpy()
        for i in range(len(table)):
            pos = start + i
            if pos in selected:
                peaks[pos] = (mz[i], it[i])
        start += len(table)
        if start % 500000 < 32768:
            print(f"[data] streamed {start:,}/{pf.metadata.num_rows:,} spectra", flush=True)

    def convert(frame):
        rows = frame.to_dict("records")
        return [{**r, "ms2_mzs": peaks[int(r["row_pos"])][0],
                 "ms2_normalized_intensities": peaks[int(r["row_pos"])][1]}
                for r in rows if int(r["row_pos"]) in peaks]

    train_records, val_records = convert(train_rows), convert(val_rows)
    del meta, train_rows, val_rows, peaks
    smiles_by_key = dict(zip(structures.key.astype(str), structures.normalized_smiles.fillna("")))
    formula_by_key = dict(zip(structures.key.astype(str), structures.molecular_formula.fillna("")))
    groups = {}
    for key, formula in formula_by_key.items():
        if key and formula and smiles_by_key.get(key):
            groups.setdefault(str(formula), []).append(key)
    formula_groups = {f: sorted(set(keys)) for f, keys in groups.items()}

    true_keys = sorted({r["key"] for r in train_records} | {r["key"] for r in val_records})
    packed = fingerprint_packed([smiles_by_key[k] for k in true_keys], 2048, workers=threads)
    fp_by_key = {k: p for k, p in zip(true_keys, packed) if p is not None}
    print(f"[data] Morgan targets cached: {len(fp_by_key):,}/{len(true_keys):,}", flush=True)
    return train_records, val_records, val_keys, smiles_by_key, formula_by_key, formula_groups, fp_by_key


def _move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.inference_mode()
def _evaluate(model, records, val_keys, formula_by_key, formula_groups, smiles_by_key,
              graph_cache, cfg, device, batch_size=128, graph_batch_size=1024):
    model.eval()
    q_by_key = {}
    for start in range(0, len(records), batch_size):
        rows = records[start:start + batch_size]
        b = _move(_collate(rows, None, cfg), device)
        emb = model.embed_spectrum(b).cpu().numpy()
        for row, z in zip(rows, emb):
            q_by_key.setdefault(row["key"], []).append(z)
    query = {k: np.mean(v, axis=0) for k, v in q_by_key.items()}
    candidate_keys = sorted({c for key in val_keys
                             for c in formula_groups.get(str(formula_by_key.get(key, "")), ())})
    graph_embeddings = {}
    for start in range(0, len(candidate_keys), graph_batch_size):
        keys, g = collate_graphs(candidate_keys[start:start + graph_batch_size],
                                 smiles_by_key, graph_cache, device)
        if g is None:
            continue
        x, edge, typ, batch_idx, n_graphs = g
        z = model.graph(x, edge, typ, batch_idx, n_graphs).cpu().numpy()
        graph_embeddings.update({k: v for k, v in zip(keys, z)})
        if (start + graph_batch_size) % (graph_batch_size * 10) == 0:
            print(f"[eval] graph embeddings {min(start + graph_batch_size, len(candidate_keys)):,}/"
                  f"{len(candidate_keys):,}", flush=True)

    ranks = {}
    for key in sorted(val_keys & set(query)):
        formula = str(formula_by_key.get(key, ""))
        candidates = [k for k in formula_groups.get(formula, ()) if k in graph_embeddings]
        if key not in candidates:
            continue
        q = query[key]
        scores = np.asarray([float(np.dot(q, graph_embeddings[k])) for k in candidates])
        order = np.argsort(-scores, kind="stable")
        ranks[key] = int(np.flatnonzero(np.asarray(candidates, dtype=object)[order] == key)[0] + 1)
    rr = np.asarray([1.0 / r for r in ranks.values()], dtype=np.float64)
    values = np.asarray(list(ranks.values()), dtype=np.int64)
    return {
        "formula_mrr": float(rr.mean()) if len(rr) else 0.0,
        "top1": float((values == 1).mean()) if len(values) else 0.0,
        "hit25": float((values <= 25).mean()) if len(values) else 0.0,
        "median_rank": float(np.median(values)) if len(values) else 0.0,
        "molecules": len(ranks), "ranks_by_key": ranks,
    }


def _train_grouped(model, train_records, val_key_set, smiles_by_key, formula_by_key,
                   formula_groups, fp_by_key, cfg, args, device):
    """Train a single mean spectrum embedding and ranking loss per molecule."""
    groups = {}
    for row in train_records:
        groups.setdefault(str(row["key"]), []).append(row)
    rng = np.random.default_rng(args.seed)
    train_groups = []
    for key in sorted(groups):
        rows = groups[key]
        if key in val_key_set or fp_by_key.get(key) is None:
            continue
        if len(rows) > args.max_group_spectra:
            chosen = rng.choice(len(rows), size=args.max_group_spectra, replace=False)
            rows = [rows[int(i)] for i in sorted(chosen)]
        train_groups.append((key, rows))
    if not train_groups:
        raise ValueError("No molecule groups available for grouped training")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(train_groups) / args.group_batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps * args.epochs)
    graph_cache = {}
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_groups))
        losses, pair_losses, bce_losses, used_pairs = [], [], [], 0
        for start in range(0, len(order), args.group_batch_size):
            batch_groups = [train_groups[int(i)] for i in order[start:start + args.group_batch_size]]
            rows, row_group = [], []
            for gi, (_, group_rows) in enumerate(batch_groups):
                rows.extend(group_rows)
                row_group.extend([gi] * len(group_rows))
            targets = np.stack([
                np.unpackbits(fp_by_key[str(row["key"])], count=cfg.fpnet.nbits).astype(np.float32)
                for row in rows
            ])
            batch = _move(_collate(rows, targets, cfg), device)
            feat = model.spectrum.encode(batch["mz"], batch["inten"], batch["pad"],
                                         batch["prec"], batch["adduct"], batch["instr"],
                                         batch["ce"], batch["mode"])
            q_each = F.normalize(model.sproj(feat), dim=-1)
            group_index = torch.as_tensor(row_group, dtype=torch.long, device=device)
            q = torch.zeros((len(batch_groups), q_each.shape[-1]), device=device, dtype=q_each.dtype)
            q.index_add_(0, group_index, q_each)
            counts = torch.bincount(group_index, minlength=len(batch_groups)).to(q.dtype).clamp(min=1)
            # Match inference: average individually normalized spectrum vectors.
            q = q / counts[:, None]
            bce = F.binary_cross_entropy_with_logits(model.spectrum.head(feat), batch["target"])

            pools, graph_keys = [], [key for key, _ in batch_groups]
            for key, _ in batch_groups:
                formula = str(formula_by_key.get(key, ""))
                choices = [k for k in formula_groups.get(formula, ())
                           if k != key and k not in val_key_set]
                n = min(len(choices), args.negative_pool)
                chosen = rng.choice(choices, size=n, replace=False).tolist() if n else []
                pools.append(chosen)
                graph_keys.extend(chosen)

            keys, graph_batch = collate_graphs(graph_keys, smiles_by_key, graph_cache, device)
            pair_terms = []
            if graph_batch is not None:
                x, edge, bond, batch_index, n_graphs = graph_batch
                graph_emb = model.graph(x, edge, bond, batch_index, n_graphs)
                key_to_i = {k: i for i, k in enumerate(keys)}
                for i, ((key, _), pool) in enumerate(zip(batch_groups, pools)):
                    pos = key_to_i.get(key)
                    neg = [key_to_i[k] for k in pool if k in key_to_i]
                    if pos is None or not neg:
                        continue
                    with torch.no_grad():
                        neg_scores = graph_emb[neg] @ q[i]
                        hk = min(args.hard_k, len(neg))
                        hard_ix = torch.topk(neg_scores, k=hk).indices.tolist()
                        remaining = [j for j in range(len(neg)) if j not in set(hard_ix)]
                        rk = min(args.random_k, max(0, len(remaining)))
                        pick = rng.choice(remaining, size=rk, replace=False).tolist() if rk else []
                        chosen = [neg[j] for j in hard_ix + pick]
                        if not chosen:
                            chosen = [neg[int(torch.argmax(neg_scores).item())]]
                    scores = torch.cat([graph_emb[pos:pos + 1] @ q[i], graph_emb[chosen] @ q[i]]) / args.temperature
                    pair_terms.append(F.cross_entropy(
                        scores.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device)))
            pair = torch.stack(pair_terms).mean() if pair_terms else torch.zeros((), device=device)
            loss = pair + args.fp_aux_weight * bce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            losses.append(float(loss.detach())); pair_losses.append(float(pair.detach()))
            bce_losses.append(float(bce.detach())); used_pairs += len(pair_terms)
            if (start // args.group_batch_size + 1) % 100 == 0:
                print(f"[train-grouped] epoch={epoch+1} batch={start//args.group_batch_size+1}/{steps} "
                      f"loss={np.mean(losses[-100:]):.4f} spectra={len(rows):,}", flush=True)
        print(f"[train-grouped] epoch={epoch+1}/{args.epochs} loss={np.mean(losses):.4f} "
              f"listwise={np.mean(pair_losses):.4f} fp_bce={np.mean(bce_losses):.4f} "
              f"molecules_with_decoys={used_pairs:,} groups={len(train_groups):,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", default=None)
    ap.add_argument("--out-dir", default="/kaggle/working/graphnet-results")
    ap.add_argument("--source-holdout", default="enveda-np-examples")
    ap.add_argument("--max-train-spectra", type=int, default=100_000)
    ap.add_argument("--max-val-spectra-per-key", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--graph-layers", type=int, default=3)
    ap.add_argument("--negative-pool", type=int, default=16)
    ap.add_argument("--hard-k", type=int, default=6)
    ap.add_argument("--random-k", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--fp-aux-weight", type=float, default=0.25)
    ap.add_argument("--grouped-training", action="store_true")
    ap.add_argument("--group-batch-size", type=int, default=64)
    ap.add_argument("--max-group-spectra", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"metric-pinned RDKit 2026.03.3 required, found {rdBase.rdkitVersion}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for graph contrastive training")
    train_path = args.train_path or "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"
    if not os.path.exists(train_path):
        raise FileNotFoundError(train_path)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = "cuda"

    structures = structure_table(train_path, cache=os.path.join(out_dir, "structures.parquet"), workers=args.threads)
    cfg = load_config(None, {
        "paths.train": train_path, "paths.working": out_dir, "paths.artifacts": out_dir,
        "seed": args.seed, "num_threads": args.threads,
        "fpnet.max_train_spectra": args.max_train_spectra, "fpnet.epochs": args.epochs,
        "fpnet.d_model": args.d_model, "fpnet.layers": args.layers,
        "fpnet.heads": args.heads, "fpnet.batch_size": args.batch_size,
        "fpnet.max_peaks": args.max_peaks, "fpnet.lr": 1e-4,
    })
    (train_records, val_records, val_keys, smiles_by_key, formula_by_key,
     formula_groups, fp_by_key) = _records(
        train_path, structures, args.source_holdout, args.max_train_spectra,
        args.max_val_spectra_per_key, args.seed, args.threads, out_dir)

    model = make_pair_model(cfg, hidden=args.hidden, graph_layers=args.graph_layers).to(device)
    if args.grouped_training:
        _train_grouped(model, train_records, set(val_keys), smiles_by_key,
                       formula_by_key, formula_groups, fp_by_key, cfg, args, device)
        report = _evaluate(model, val_records, set(val_keys), formula_by_key,
                           formula_groups, smiles_by_key, {}, cfg, device)
        report.update({
            "architecture": "molecule-grouped spectrum-transformer + molecular-graph ranker",
            "train_spectra": len(train_records),
            "train_molecules": len(set(str(r["key"]) for r in train_records)),
            "epochs": args.epochs, "negative_pool": args.negative_pool,
            "temperature": args.temperature, "source_holdout": args.source_holdout,
            "group_batch_size": args.group_batch_size,
            "max_group_spectra": args.max_group_spectra,
        })
        out = os.path.join(out_dir, "graphnet_source_validation.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        torch.save({"state_dict": model.state_dict(), "config": vars(args), "validation": report},
                   os.path.join(out_dir, "spectrum_graph_ranker.pt"))
        print("[result] " + json.dumps({k: v for k, v in report.items() if k != "ranks_by_key"}, sort_keys=True), flush=True)
        print(f"[result] saved {out}", flush=True)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(train_records) / args.batch_size)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * args.epochs)
    rng = np.random.default_rng(args.seed)
    val_key_set = set(val_keys)
    graph_cache: Dict[str, object] = {}

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_records))
        losses, ce_losses, bce_losses, used_pairs = [], [], [], 0
        for start in range(0, len(order), args.batch_size):
            rows = [train_records[int(i)] for i in order[start:start + args.batch_size]]
            target_rows = [fp_by_key.get(r["key"]) for r in rows]
            keep = [i for i, t in enumerate(target_rows) if t is not None]
            rows = [rows[i] for i in keep]
            target_rows = [target_rows[i] for i in keep]
            if not rows:
                continue
            targets = np.stack([np.unpackbits(t, count=cfg.fpnet.nbits).astype(np.float32)
                                for t in target_rows])
            b = _move(_collate(rows, targets, cfg), device)
            feat = model.spectrum.encode(b["mz"], b["inten"], b["pad"], b["prec"],
                                         b["adduct"], b["instr"], b["ce"], b["mode"])
            q = F.normalize(model.sproj(feat), dim=-1)
            fp_logits = model.spectrum.head(feat)
            bce = F.binary_cross_entropy_with_logits(fp_logits, b["target"])

            pool_by_row = []
            graph_keys = [r["key"] for r in rows]
            for row in rows:
                formula = str(formula_by_key.get(row["key"], ""))
                choices = [k for k in formula_groups.get(formula, ())
                           if k != row["key"] and k not in val_key_set]
                if choices:
                    n = min(len(choices), args.negative_pool)
                    chosen = rng.choice(choices, size=n, replace=False).tolist()
                else:
                    chosen = []
                pool_by_row.append(chosen)
                graph_keys.extend(chosen)

            keys, g = collate_graphs(graph_keys, smiles_by_key, graph_cache, device)
            if g is None:
                pair_loss = torch.zeros((), device=device)
                n_pairs = 0
            else:
                x, edge, typ, batch_idx, n_graphs = g
                ge = model.graph(x, edge, typ, batch_idx, n_graphs)
                key_to_i = {k: i for i, k in enumerate(keys)}
                losses_pair = []
                for i, (row, pool) in enumerate(zip(rows, pool_by_row)):
                    pos = key_to_i.get(row["key"])
                    neg = [key_to_i[k] for k in pool if k in key_to_i]
                    if pos is None or not neg:
                        continue
                    with torch.no_grad():
                        neg_scores = ge[neg] @ q[i]
                        hk = min(args.hard_k, len(neg))
                        hard_ix = torch.topk(neg_scores, k=hk).indices.tolist()
                        remaining = [j for j in range(len(neg)) if j not in set(hard_ix)]
                        rk = min(args.random_k, max(0, len(neg) - len(hard_ix)))
                        if rk:
                            pick = rng.choice(remaining, size=rk, replace=False).tolist() if remaining else []
                        else:
                            pick = []
                        selected = [neg[j] for j in hard_ix + pick]
                        if not selected:
                            selected = [neg[int(torch.argmax(neg_scores).item())]]
                    scores = torch.cat([ge[pos:pos + 1] @ q[i], ge[selected] @ q[i]], dim=0) / args.temperature
                    losses_pair.append(F.cross_entropy(scores.unsqueeze(0),
                                                       torch.zeros(1, dtype=torch.long, device=device)))
                n_pairs = len(losses_pair)
                pair_loss = torch.stack(losses_pair).mean() if losses_pair else torch.zeros((), device=device)

            loss = pair_loss + args.fp_aux_weight * bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(float(loss.detach())); ce_losses.append(float(pair_loss.detach()))
            bce_losses.append(float(bce.detach())); used_pairs += n_pairs
            if (start // args.batch_size + 1) % 100 == 0:
                print(f"[train] epoch={epoch+1} batch={start//args.batch_size+1}/{steps} "
                      f"loss={np.mean(losses[-100:]):.4f} pairs={used_pairs:,}", flush=True)
        print(f"[train] epoch={epoch+1}/{args.epochs} loss={np.mean(losses):.4f} "
              f"listwise={np.mean(ce_losses):.4f} fp_bce={np.mean(bce_losses):.4f} "
              f"queries_with_decoys={used_pairs:,}", flush=True)

    report = _evaluate(model, val_records, val_key_set, formula_by_key, formula_groups,
                       smiles_by_key, graph_cache, cfg, device)
    report.update({"architecture": "spectrum-transformer + molecular-graph message passing",
                   "train_spectra": len(train_records), "epochs": args.epochs,
                   "negative_pool": args.negative_pool, "temperature": args.temperature,
                   "source_holdout": args.source_holdout})
    out = os.path.join(out_dir, "graphnet_source_validation.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    torch.save({"state_dict": model.state_dict(), "config": vars(args), "validation": report},
               os.path.join(out_dir, "spectrum_graph_ranker.pt"))
    print("[result] " + json.dumps({k: v for k, v in report.items() if k != "ranks_by_key"}, sort_keys=True), flush=True)
    print(f"[result] saved {out}", flush=True)


if __name__ == "__main__":
    main()
