"""Evaluate graph rescoring only within same-formula candidate groups.

The graph ranker is trained with exact-formula decoys.  This source-heldout
experiment therefore preserves the baseline's order between formula groups
and asks whether graph scores improve ordering among same-formula isomers in
the actual candidate list.  It uses the 250 ``enveda-np-examples`` identities,
purges all of their spectra from the retrieval library, and never reads the
competition's visible test labels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from casmi.config import load_config
from casmi.graphnet import collate_graphs, make_pair_model
from casmi.pipeline import Pipeline
from scripts._common import load_fpnet, load_library, load_pool, load_ranker


def _move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _records(group: pd.DataFrame, key: str) -> list[dict]:
    rows = group.copy()
    rows["key"] = str(key)
    rows["molecule_id"] = str(key)
    return rows.to_dict("records")


def _formula(smiles: str, cache: dict[str, str]) -> str:
    if smiles not in cache:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        cache[smiles] = CalcMolFormula(mol) if mol is not None else ""
    return cache[smiles]


@torch.inference_mode()
def _graph_scores(model, records_by_key, candidates, smiles_by_key, cfg, device,
                  batch_size: int, graph_batch_size: int):
    from casmi.fpnet import _collate

    graph_cache = {}
    queries: dict[str, np.ndarray] = {}
    for key, records in records_by_key.items():
        embeddings = []
        for start in range(0, len(records), batch_size):
            batch = _move(_collate(records[start:start + batch_size], None, cfg), device)
            embeddings.append(model.embed_spectrum(batch).cpu().numpy())
        queries[key] = np.mean(np.concatenate(embeddings, axis=0), axis=0)

    candidate_keys = sorted({key for keys in candidates.values() for key in keys})
    embedding_by_key = {}
    for start in range(0, len(candidate_keys), graph_batch_size):
        keys, graph_batch = collate_graphs(candidate_keys[start:start + graph_batch_size],
                                           smiles_by_key, graph_cache, device)
        if graph_batch is None:
            continue
        x, edge, bond, batch_index, n_graphs = graph_batch
        embeddings = model.graph(x, edge, bond, batch_index, n_graphs).cpu().numpy()
        embedding_by_key.update({k: v for k, v in zip(keys, embeddings)})
        done = min(start + graph_batch_size, len(candidate_keys))
        if done % (graph_batch_size * 10) == 0 or done == len(candidate_keys):
            print(f"[graph] embedded {done:,}/{len(candidate_keys):,} candidates", flush=True)

    scores = {}
    for key, cand_keys in candidates.items():
        query = queries.get(key)
        valid = [k for k in cand_keys if k in embedding_by_key]
        scores[key] = {k: float(np.dot(query, embedding_by_key[k])) for k in valid}
    return scores


def _orders(base_keys, graph_scores, formula_by_key, weight: float):
    """Use the same slots for each formula, including interleaved groups."""
    if weight == 0:
        return list(base_keys)
    groups: dict[str, list[int]] = {}
    for i, key in enumerate(base_keys):
        formula = formula_by_key.get(key)
        if formula and key in graph_scores:
            groups.setdefault(formula, []).append(i)
    out = list(base_keys)
    for slots in groups.values():
        if len(slots) <= 1:
            continue
        keys = [base_keys[i] for i in slots]
        local = {key: i + 1 for i, key in enumerate(keys)}
        graph_order = sorted(keys, key=lambda k: (-graph_scores[k], local[k]))
        graph_rank = {key: i + 1 for i, key in enumerate(graph_order)}
        score = {
            key: 1.0 / (1.0 + local[key]) + weight / (1.0 + graph_rank[key])
            for key in keys
        }
        for slot, key in zip(slots, sorted(keys, key=lambda k: (-score[k], local[k]))):
            out[slot] = key
    return out


def _mrr(ranks):
    return float(np.mean([1.0 / r if r else 0.0 for r in ranks]))


def _paired_bootstrap(base, new, seed=20261027, n_boot=10000):
    rng = np.random.default_rng(seed)
    delta = np.asarray(new, np.float64) - np.asarray(base, np.float64)
    draws = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[draws].mean(axis=1)
    return {
        "delta_mrr": float(delta.mean()),
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "wins": int(np.sum(delta > 0)),
        "losses": int(np.sum(delta < 0)),
        "ties": int(np.sum(delta == 0)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default="artifacts/pairwise-smoke-data.parquet")
    ap.add_argument("--checkpoint", default="pulled_graphnet_seed27/graphnet-results/spectrum_graph_ranker.pt")
    ap.add_argument("--out", default="graphnet_formula_conditioned_validation")
    ap.add_argument("--max-spectra-per-key", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--graph-batch-size", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-fragmentation", action="store_true",
                    help="fast approximate baseline; omit MetFrag features")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_args = checkpoint["config"]
    cfg = load_config(None, {
        # Keep the inference library/pool cache keys aligned with the baseline
        # artifacts; model seed has no effect on the saved checkpoint shape.
        "seed": 0,
        "num_threads": args.threads,
        "fpnet.d_model": int(model_args["d_model"]),
        "fpnet.layers": int(model_args["layers"]),
        "fpnet.heads": int(model_args["heads"]),
        "fpnet.batch_size": int(model_args["batch_size"]),
        "fpnet.max_peaks": int(model_args["max_peaks"]),
        "fpnet.dropout": 0.1,
        "paths.working": str(ROOT),
        "paths.artifacts": str(ROOT / "artifacts"),
    })
    if args.skip_fragmentation:
        cfg.frag.enabled = False

    panel = pd.read_parquet(args.panel)
    panel = panel.loc[panel.ingest_lib.eq("enveda-np-examples")].copy()
    panel["inchikey14"] = panel.inchikey14.astype(str)

    # The competition metric canonicalizes tautomers.  The raw first InChIKey
    # block in the source parquet is not always the metric identity, so use the
    # cached training-structure table for both purging and scoring.
    library = load_library(cfg)
    raw_to_metric = dict(zip(library.structures.inchikey14.astype(str),
                             library.structures.key.astype(str)))
    panel["key"] = panel.inchikey14.map(raw_to_metric)
    missing = int(panel.key.isna().sum())
    panel = panel.dropna(subset=["key"]).copy()
    panel["key"] = panel.key.astype(str)
    panel = panel.groupby("key", sort=False, group_keys=False).head(args.max_spectra_per_key)
    groups = {str(key): frame for key, frame in panel.groupby("key", sort=False)}
    if not groups:
        raise RuntimeError("source-heldout panel is empty after metric-key mapping")
    keys = set(groups)
    print(f"[panel] {len(groups)} molecules / {len(panel)} spectra; "
          f"unmapped spectra={missing}; device={device}", flush=True)

    library = library.purge(keys)
    pool = load_pool(cfg)
    pipeline = Pipeline(cfg, library, pool, fpnet=load_fpnet(cfg), ranker=load_ranker(cfg))

    base_candidates: dict[str, list[str]] = {}
    smiles_by_key: dict[str, str] = {}
    baseline_orders: dict[str, list[str]] = {}
    for i, (key, group) in enumerate(groups.items(), start=1):
        scored = pipeline.score_molecule(group)
        smiles, ranked_keys = pipeline.ranked_list(scored, cfg.inference.topn)
        baseline_orders[key] = ranked_keys
        base_candidates[key] = ranked_keys
        smiles_by_key.update(dict(zip(ranked_keys, smiles)))
        if i % 25 == 0 or i == len(groups):
            print(f"[base] {i}/{len(groups)}; candidate count={scored.get('n_candidates', 0)}", flush=True)

    model = make_pair_model(cfg, hidden=int(model_args["hidden"]),
                            graph_layers=int(model_args["graph_layers"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    records_by_key = {key: _records(group, key)
                      for key, group in groups.items()}
    graph_scores = _graph_scores(model, records_by_key, base_candidates, smiles_by_key,
                                 cfg, device, args.batch_size, args.graph_batch_size)

    formula_cache: dict[str, str] = {}
    formula_by_key = {key: _formula(smiles, formula_cache)
                      for key, smiles in smiles_by_key.items()}
    truth_ranks = {}
    base_rr, base_top1 = [], []
    for key, order in baseline_orders.items():
        rank = order.index(key) + 1 if key in order else 0
        truth_ranks[key] = {"baseline_rank": rank}
        base_rr.append(1.0 / rank if rank else 0.0)
        base_top1.append(int(rank == 1))

    result = {
        "method": "graph rerank within original same-formula rank slots",
        "panel": "enveda-np-examples source-heldout; all panel identities purged from retrieval library",
        "checkpoint_seed": int(model_args["seed"]),
        "molecules": len(groups),
        "baseline_mrr": _mrr([x["baseline_rank"] for x in truth_ranks.values()]),
        "baseline_top1": float(np.mean(base_top1)),
        "fragmentation_disabled": bool(args.skip_fragmentation),
        "weights": {},
    }
    base_rr_arr = np.asarray(base_rr, np.float64)
    for weight in (0.00, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50):
        new_rr = []
        new_top1 = 0
        for key, base in baseline_orders.items():
            order = _orders(base, graph_scores.get(key, {}), formula_by_key, weight)
            rank = order.index(key) + 1 if key in order else 0
            new_rr.append(1.0 / rank if rank else 0.0)
            new_top1 += int(rank == 1)
        new_rr_arr = np.asarray(new_rr, np.float64)
        result["weights"][str(weight)] = {
            "mrr": float(new_rr_arr.mean()),
            "top1": float(new_top1 / len(groups)),
            **_paired_bootstrap(base_rr_arr, new_rr_arr),
        }

    rows = []
    for key, base in baseline_orders.items():
        scores = graph_scores.get(key, {})
        formulas = {formula_by_key.get(k, "") for k in base}
        base_formula = formula_by_key.get(base[0], "") if base else ""
        same_formula = [k for k in base if formula_by_key.get(k, "") == base_formula]
        ranked_same = sorted(same_formula, key=lambda k: (-scores.get(k, -1e9), base.index(k)))
        graph_top = ranked_same[0] if ranked_same else ""
        vals = sorted([scores[k] for k in same_formula if k in scores], reverse=True)
        margin = float(vals[0] - vals[1]) if len(vals) >= 2 else 0.0
        rows.append({"key": key, "baseline_rank": truth_ranks[key]["baseline_rank"],
                     "base_formula_candidates": len(same_formula),
                     "formula_count_in_list": len(formulas),
                     "graph_top_same_formula": graph_top,
                     "graph_top_is_truth": bool(graph_top == key),
                     "graph_margin": margin})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    print(json.dumps(result, indent=2), flush=True)
    print(f"[save] {out.with_suffix('.json')} and {out.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
