"""Paired bootstrap for graph multi-spectrum pooling and auxiliary-head ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path,
                    default=Path("graphnet_pooling_ablation_seed2027_matched.json"))
    ap.add_argument("--reference", type=Path,
                    default=Path("pulled_graphnet_seed27/graphnet-results/graphnet_source_validation.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("graphnet_pooling_ablation_paired.json"))
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261027)
    args = ap.parse_args()

    result = json.loads(args.input.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    base = result["pooling"]["graph_mean"]["ranks_by_key"]
    rng = np.random.default_rng(args.seed)
    comparisons = {}
    methods = dict(result["pooling"])
    methods.update({f"matched_fpnet_rank_fusion_{w}": v for w, v in
                    result["rank_fusion_graph_mean_matched_fpnet"].items()})
    for name, values in methods.items():
        ranks = values["ranks_by_key"]
        keys = sorted(set(base) & set(ranks))
        delta = np.asarray([1.0 / ranks[k] - 1.0 / base[k] for k in keys], dtype=np.float64)
        boot = np.empty(args.bootstrap, dtype=np.float64)
        for lo in range(0, args.bootstrap, 1000):
            n = min(1000, args.bootstrap - lo)
            ix = rng.integers(0, len(delta), size=(n, len(delta)))
            boot[lo:lo + n] = delta[ix].mean(axis=1)
        comparisons[name] = {
            "shared_molecules": len(keys), "delta_mrr_vs_graph_mean": float(delta.mean()),
            "paired_bootstrap_95ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "wins": int(np.sum(delta > 0)), "losses": int(np.sum(delta < 0)),
            "ties": int(np.sum(delta == 0)),
        }
    reference_ranks = reference["ranks_by_key"]
    common = sorted(set(base) & set(reference_ranks))
    mismatches = [k for k in common if int(base[k]) != int(reference_ranks[k])]
    output = {
        "comparison": "per-molecule reciprocal rank, paired molecule bootstrap",
        "bootstrap_samples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "graph_mean_reproduction": {
            "shared_molecules": len(common),
            "reference_mrr": float(reference["formula_mrr"]),
            "local_mrr": float(result["pooling"]["graph_mean"]["mrr"]),
            "rank_mismatches": len(mismatches),
            "mismatch_keys": mismatches,
        },
        "comparisons": comparisons,
    }
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "graph_mean_reproduction": output["graph_mean_reproduction"],
        "comparisons": {k: {x: v[x] for x in ("delta_mrr_vs_graph_mean", "paired_bootstrap_95ci", "wins", "losses", "ties")}
                        for k, v in comparisons.items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
