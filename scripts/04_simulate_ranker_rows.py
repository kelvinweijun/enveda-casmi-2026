"""Step 4: simulate ranker training rows on the *simulation* hold-out.

The rows come from ``pseudo_sim.parquet`` (disjoint from the evaluation set
built by 03), so 07_evaluate.py measures generalisation instead of
memorisation.

Two passes are available:

* ``--pass c1`` class-1-like: the library keeps the molecule's other spectra
  (only the exact query rows are excluded), so the library channel is live and
  the ranker learns to use direct-match scores and their depth ordering
  (the hidden test is ~97% in this regime: pool_lib_max >= 0.99).
* ``--pass c0`` class-2-like: every spectrum of the hold-out keys is purged
  (rows are already in ``rank_rows.npz`` from the historical run).

Each pass writes its own ``rank_rows_<pass>.npz``; 05_train_ranker merges them.
"""
import argparse

from _common import build_config, common_parser, load_fpnet, load_pool, load_validation_library, simulation_inputs


def main() -> None:
    parser = common_parser("Simulate ranker training rows")
    parser.add_argument("--pass", dest="sim_pass", choices=("c1", "c0"), required=True)
    cli = parser.parse_args()
    cfg = build_config(cli)

    from casmi.pipeline import Pipeline
    from casmi.prior import load_popularity
    from casmi.ranker import save_rows
    from casmi.simulate import simulate_rows

    sim_df, sim_labels, sim_keys, exclude = simulation_inputs(cfg)
    mode = cfg.validation.mode
    cfg.validation.mode = "class1"          # live library (query rows still excluded)
    library = load_validation_library(cfg, sim_keys, exclude)
    cfg.validation.mode = mode
    if cli.sim_pass == "c0":
        library = library.purge(sim_keys)   # class-2-like view of the same cache
    pool = load_pool(cfg)
    pipeline = Pipeline(cfg, library, pool, fpnet=load_fpnet(cfg), ranker=None,
                        popularity=load_popularity(cfg))
    X, Y, M = simulate_rows(pipeline, sim_df, sim_labels, cfg,
                            class1=(cli.sim_pass == "c1"))
    out = f"{cfg.paths.artifacts}/rank_rows_{cli.sim_pass}.npz"
    save_rows(X, Y, M, out)
    print(f"[save] {out} ({len(X):,} rows, {int(M.sum()):,} class-1)", flush=True)


if __name__ == "__main__":
    main()
