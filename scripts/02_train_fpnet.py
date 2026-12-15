"""Step 2: train the spectrum -> fingerprint network (identity-disjoint split).

With ``validation.fpnet_fold=true`` the evaluation + simulation hold-out keys
are excluded from training entirely (they become the net's validation keys) -
do this for local scoring, otherwise FPNet memorises the pseudo-test
structures.  Leave it false on Kaggle to train on all of train.parquet.
"""
import json
import os

from _common import build_config, common_parser


def holdout_keys_for_fpnet(cfg) -> set:
    if not cfg.validation.fpnet_fold:
        return set()
    keys = set()
    for name in ("holdout_keys.json", "sim_holdout_keys.json"):
        path = os.path.join(cfg.paths.artifacts, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                keys |= set(json.load(fh))
    print(f"[fpnet] purging {len(keys)} hold-out structures from training", flush=True)
    return keys


def main() -> None:
    args = common_parser("Train FPNet").parse_args()
    cfg = build_config(args)

    from casmi.fpnet import train_fpnet

    train_fpnet(cfg, structures=None, holdout_keys=holdout_keys_for_fpnet(cfg) or None)


if __name__ == "__main__":
    main()
