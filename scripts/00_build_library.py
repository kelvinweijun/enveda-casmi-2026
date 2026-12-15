"""Step 0: build the structure table (metric keys) and the spectral library index."""
from _common import build_config, common_parser, library_path


def main() -> None:
    args = common_parser("Build the spectral library index").parse_args()
    cfg = build_config(args)

    from casmi.library import SpectralLibrary, structure_table

    structures = structure_table(cfg.paths.train,
                                 cache=f"{cfg.paths.artifacts}/structures.parquet",
                                 workers=cfg.num_threads)
    lib = SpectralLibrary.build(cfg, structures=structures)
    if cfg.library.cache:
        lib.save(library_path(cfg))
        print(f"[save] {library_path(cfg)}", flush=True)


if __name__ == "__main__":
    main()
