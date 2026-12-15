"""Step 6: run the full pipeline on the competition test set -> submission.csv."""
import os

import pandas as pd

from _common import build_config, build_pipeline, common_parser


def main() -> None:
    args = common_parser("Run inference on the test set").parse_args()
    cfg = build_config(args)

    test_df = pd.read_parquet(cfg.paths.test)
    sample = pd.read_csv(cfg.paths.sample_submission)
    pipeline = build_pipeline(cfg)
    submission = pipeline.run(test_df, sample=sample)
    out = os.path.join(cfg.paths.working, "submission.csv")
    submission.to_csv(out, index=False)
    print(f"[save] {out} ({len(submission)} rows)", flush=True)


if __name__ == "__main__":
    main()
