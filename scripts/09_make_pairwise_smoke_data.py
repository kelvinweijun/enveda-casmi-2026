"""Create a tiny train/held-source parquet for a local implementation check.

It reads only the first 1,024 rows of a large training row group and the small
enveda-np-examples row group. It never touches test.parquet.
"""
from __future__ import annotations

import argparse
import os

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="train.parquet")
    parser.add_argument("--output", default="artifacts/pairwise-smoke-data.parquet")
    parser.add_argument("--train-rows", type=int, default=1024)
    args = parser.parse_args()

    columns = [
        "inchikey14", "precursor_mz", "adduct", "instrument_type",
        "ionization_mode", "collision_energy_ev", "ingest_lib", "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(args.source)
    if pf.metadata.num_row_groups < 21:
        raise RuntimeError("expected the competition train parquet layout")

    chunks = []
    used = 0
    for batch in pf.iter_batches(columns=columns, row_groups=[0], batch_size=512):
        take = min(batch.num_rows, args.train_rows - used)
        if take <= 0:
            break
        chunks.append(batch.slice(0, take))
        used += take
        if used >= args.train_rows:
            break

    # In the released parquet, this final row group is the small natural-product
    # source used for the source-disjoint panel.
    for batch in pf.iter_batches(columns=columns, row_groups=[20], batch_size=512):
        chunks.append(batch)

    table = pa.Table.from_batches(chunks)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    pq.write_table(table, args.output, compression="zstd")
    print(f"wrote {table.num_rows:,} spectra ({used:,} training rows + "
          f"{table.num_rows - used:,} source-holdout rows) to {args.output}")


if __name__ == "__main__":
    main()
