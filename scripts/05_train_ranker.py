"""Step 5: train the GBDT ranker ensemble on the simulated rows.

Uses the current class-1 and class-2 simulation files when both are present.
It falls back to the legacy ``rank_rows.npz`` only when neither new pass
exists, and refuses to mix stale legacy rows into a fresh two-pass run.
"""
import glob
import os

from _common import build_config, common_parser, ranker_path


def main() -> None:
    args = common_parser("Train the ranker ensemble").parse_args()
    cfg = build_config(args)

    import numpy as np

    from casmi.ranker import train_ranker

    paths = [
        os.path.join(cfg.paths.artifacts, f"rank_rows_{pass_name}.npz")
        for pass_name in ("c1", "c0")
    ]
    present = [os.path.exists(path) for path in paths]
    if any(present) and not all(present):
        raise SystemExit("both rank_rows_c1.npz and rank_rows_c0.npz are required; run both 04 passes")
    if not any(present):
        # Backward-compatible fallback for a historical class-2-only cache.
        paths = sorted(glob.glob(os.path.join(cfg.paths.artifacts, "rank_rows*.npz")))
        paths = [p for p in paths if ".bak." not in p]
    if not paths:
        raise SystemExit("no rank_rows*.npz artefacts found")
    Xs, Ys, Ms = [], [], []
    for path in paths:
        z = np.load(path, allow_pickle=False)
        Xs.append(z["X"])
        Ys.append(z["Y"])
        Ms.append(z["M"])
        print(f"[load] {path}: {len(z['X']):,} rows, {int((z['M'] == 1).sum()):,} class-1", flush=True)
    X = np.concatenate(Xs).astype(np.float32)
    Y = np.concatenate(Ys)
    M = np.concatenate(Ms)
    print(f"[train] {len(X):,} rows, {int(Y.sum()):,} positives, {int(M.sum()):,} class-1", flush=True)
    ranker = train_ranker(X, Y, M, cfg)
    path = ranker_path(cfg)
    ranker.save(path)
    print(f"[save] {path} ({len(ranker.models)} models)", flush=True)


if __name__ == "__main__":
    main()
