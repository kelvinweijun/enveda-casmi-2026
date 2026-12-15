"""Step 7: score the pipeline on the pseudo test set (the only score you may trust)."""
import json
import os

from _common import (build_config, common_parser, load_fpnet, load_pool, load_pubchem,
                     load_ranker, load_validation_library, validation_inputs)


def main() -> None:
    args = common_parser("Evaluate on the pseudo test set").parse_args()
    cfg = build_config(args)

    from casmi.pipeline import Pipeline
    from casmi.prior import load_popularity
    from casmi.simulate import evaluate

    test_df, labels, keys, exclude = validation_inputs(cfg)
    library = load_validation_library(cfg, keys, exclude)
    pool = load_pool(cfg)
    if cfg.validation.pool_purge:
        n_before = len(pool.keys)
        pool = pool.without(keys)
        print(f"[validation] pool purged {n_before - len(pool.keys)} of "
              f"{n_before} hold-out structures", flush=True)
    pipeline = Pipeline(cfg, library, pool, fpnet=load_fpnet(cfg), ranker=load_ranker(cfg),
                        popularity=load_popularity(cfg), pubchem=load_pubchem(cfg, pool))
    result = evaluate(pipeline, test_df, labels, k=cfg.inference.topn)
    out = os.path.join(cfg.paths.artifacts, "validation_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result["summary"], fh, indent=2)
    result["report"].to_csv(os.path.join(cfg.paths.artifacts, "validation_ranks.csv"), index=False)
    print(f"[save] {out}", flush=True)


if __name__ == "__main__":
    main()
