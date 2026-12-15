"""Step 1: build the candidate pool (training structures + external structure files)."""
from _common import build_config, common_parser, pool_path


def main() -> None:
    args = common_parser("Build the candidate pool").parse_args()
    cfg = build_config(args)

    from casmi.candidates import CandidatePool
    from casmi.library import structure_table

    structures = structure_table(cfg.paths.train,
                                 cache=f"{cfg.paths.artifacts}/structures.parquet",
                                 workers=cfg.num_threads)
    pool = CandidatePool.build(cfg, structures=structures)
    pool.save(pool_path(cfg))
    print(f"[save] {pool_path(cfg)}", flush=True)


if __name__ == "__main__":
    main()
