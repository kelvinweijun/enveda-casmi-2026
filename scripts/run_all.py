"""Run the full pipeline: index -> pool -> disjoint validation -> FPNet
fold -> class-1/class-2 rank rows -> ranker -> evaluation -> full-data FPNet.

Test inference is opt-in so local runs do not inspect the visible placeholder.

Stages reuse their artefacts where a cache exists (structure table, library,
pool, validation library); delete the artefact to rebuild it.  Pass the same
``--set`` overrides to every stage, e.g.::

    python scripts/run_all.py --set library.max_per_structure=5
    python scripts/run_all.py --infer  # hidden-test Kaggle notebook only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    ("library", "00_build_library.py", (), ()),
    ("pool", "01_build_pool.py", (), ()),
    ("validation", "03_make_validation.py", (), ()),
    ("fpnet_validation", "02_train_fpnet.py", (), ("validation.fpnet_fold=true",)),
    ("rows_c1", "04_simulate_ranker_rows.py", ("--pass", "c1"), ()),
    ("rows_c0", "04_simulate_ranker_rows.py", ("--pass", "c0"), ()),
    ("ranker", "05_train_ranker.py", (), ()),
    ("evaluate", "07_evaluate.py", (), ()),
    # Replace the validation-fold model with a full-data model for scoring.
    ("fpnet_full", "02_train_fpnet.py", (), ("validation.fpnet_fold=false",)),
    ("infer", "06_infer.py", (), ()),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--only", default=None, help="run a single stage by name")
    parser.add_argument("--skip", default="", help="comma separated stages to skip")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--infer", action="store_true",
        help="run test inference after training (use only in the hidden-test Kaggle notebook)",
    )
    args = parser.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    for name, script, script_args, stage_sets in STAGES:
        if args.only and name != args.only:
            continue
        if name == "infer" and not args.infer:
            print("[skip] infer (pass --infer only in the hidden-test Kaggle notebook)", flush=True)
            continue
        if name in skip:
            print(f"[skip] {name}", flush=True)
            continue
        cmd = [sys.executable, os.path.join(HERE, script)]
        if args.config:
            cmd += ["--config", args.config]
        for item in (*args.set, *stage_sets):
            cmd += ["--set", item]
        cmd += list(script_args)
        print(f"[run ] {name}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        result = subprocess.run(cmd, cwd=os.path.dirname(HERE))
        if result.returncode != 0:
            raise SystemExit(f"stage {name} failed with code {result.returncode}")
        print(f"[done] {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
