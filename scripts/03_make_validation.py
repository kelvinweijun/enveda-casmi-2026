"""Step 3: materialise two *disjoint* pseudo test sets.

``val_*`` molecules become the evaluation set scored by 07_evaluate.py;
``sim_*`` molecules supply the ranker training rows via
04_simulate_ranker_rows.py.  Training the ranker on the evaluation molecules
themselves inflates the local score towards 1.0.

Artefacts (``artifacts/``):

* ``pseudo_test.parquet``, ``labels.json``, ``holdout_keys.json``
* ``pseudo_sim.parquet``, ``sim_labels.json``, ``sim_holdout_keys.json``
* ``exclude_positions.json`` - union of both sets' train rows (the shared
  validation library is built once with both removed; the class-2 mode then
  purges only the keys each stage asks for).
"""
import json
import os

from _common import build_config, common_parser


def main() -> None:
    args = common_parser("Build the pseudo test sets").parse_args()
    cfg = build_config(args)

    from casmi.library import structure_table
    from casmi.validation import build_pseudo_test, select_holdout_sets

    structures = structure_table(cfg.paths.train,
                                 cache=f"{cfg.paths.artifacts}/structures.parquet",
                                 workers=cfg.num_threads)
    eval_keys, sim_keys = select_holdout_sets(cfg, structures)
    print(f"[validation] {len(eval_keys)} evaluation keys, {len(sim_keys)} simulation keys "
          f"(mode={cfg.validation.mode})", flush=True)

    test_df, labels, excl_eval = build_pseudo_test(cfg, eval_keys, structures, prefix="val")
    sim_df, sim_labels, excl_sim = build_pseudo_test(cfg, sim_keys, structures, prefix="sim")
    exclude = sorted(excl_eval | excl_sim)

    out_dir = cfg.paths.artifacts
    os.makedirs(out_dir, exist_ok=True)
    test_df.to_parquet(os.path.join(out_dir, "pseudo_test.parquet"), index=False)
    sim_df.to_parquet(os.path.join(out_dir, "pseudo_sim.parquet"), index=False)
    with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=1)
    with open(os.path.join(out_dir, "sim_labels.json"), "w", encoding="utf-8") as fh:
        json.dump(sim_labels, fh, indent=1)
    with open(os.path.join(out_dir, "holdout_keys.json"), "w", encoding="utf-8") as fh:
        json.dump(eval_keys, fh, indent=1)
    with open(os.path.join(out_dir, "sim_holdout_keys.json"), "w", encoding="utf-8") as fh:
        json.dump(sim_keys, fh, indent=1)
    with open(os.path.join(out_dir, "exclude_positions.json"), "w", encoding="utf-8") as fh:
        json.dump(exclude, fh)
    print(f"[save] pseudo test sets -> {out_dir} "
          f"(eval={len(labels)} sim={len(sim_labels)} molecules, {len(exclude)} excluded rows)",
          flush=True)


if __name__ == "__main__":
    main()
