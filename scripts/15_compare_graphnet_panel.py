"""Paired, molecule-level comparison of graph ranker and an FPNet panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-report", required=True)
    ap.add_argument("--baseline-report", required=True)
    ap.add_argument("--baseline-key", default="same_formula_hard_mined")
    ap.add_argument("--bootstrap", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="graphnet_paired_comparison.json")
    args = ap.parse_args()

    graph = json.loads(Path(args.graph_report).read_text(encoding="utf-8"))
    baseline_blob = json.loads(Path(args.baseline_report).read_text(encoding="utf-8"))
    if "ranks_by_key" in baseline_blob:
        base = baseline_blob
    else:
        base = baseline_blob[args.baseline_key]["formula_report"]
    gr = {str(k): int(v) for k, v in graph["ranks_by_key"].items()}
    br = {str(k): int(v) for k, v in base["ranks_by_key"].items()}
    shared = sorted(set(gr) & set(br))
    if not shared:
        raise ValueError("graph and baseline reports have no shared molecule keys")

    g = np.asarray([1.0 / gr[k] for k in shared], dtype=np.float64)
    b = np.asarray([1.0 / br[k] for k in shared], dtype=np.float64)
    delta = g - b
    top1_delta = (g == 1.0).astype(np.float64) - (b == 1.0).astype(np.float64)
    rng = np.random.default_rng(args.seed)
    boot = np.empty(args.bootstrap, dtype=np.float64)
    boot_top1 = np.empty(args.bootstrap, dtype=np.float64)
    for lo in range(0, args.bootstrap, 1000):
        n = min(1000, args.bootstrap - lo)
        ix = rng.integers(0, len(shared), size=(n, len(shared)))
        boot[lo:lo + n] = delta[ix].mean(axis=1)
        boot_top1[lo:lo + n] = top1_delta[ix].mean(axis=1)

    result = {
        "graph_molecules": len(gr),
        "baseline_molecules": len(br),
        "shared_molecules": len(shared),
        "graph_coverage_of_baseline": len(shared) / max(1, len(br)),
        "graph_formula_mrr_shared": float(g.mean()),
        "baseline_formula_mrr_shared": float(b.mean()),
        "delta_formula_mrr": float(delta.mean()),
        "paired_bootstrap_95ci": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "top1_delta": float(top1_delta.mean()),
        "paired_bootstrap_top1_95ci": [float(x) for x in np.quantile(boot_top1, [0.025, 0.975])],
        "wins": int(np.sum(delta > 0)),
        "losses": int(np.sum(delta < 0)),
        "ties": int(np.sum(delta == 0)),
        "baseline_key": args.baseline_key,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
