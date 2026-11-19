"""Compact the flows table into transitions: pickup zone -> dropoff zone, by weekday and hour.

Usage: python scripts/build_transitions.py
Reads data/processed/yellow_flows_hourly.parquet (about 76 million rows, read one row group at a time).
Writes data/processed/yellow_transitions.parquet with one row per (is_test, year, weekday, hour, pu_zone, do_zone):
trips, duration_sum (seconds) and duration_n. The date is summed out (the year is kept, for cross-validation by year); is_test is 0 for 2022-2024, 1 for 2025-2026.
The simulator reads this table instead of the flows table.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FLOWS = ROOT / "data" / "processed" / "yellow_flows_hourly.parquet"
OUT = ROOT / "data" / "processed" / "yellow_transitions.parquet"

KEYS = ["is_test", "year", "weekday", "hour", "pu_zone", "do_zone"]
VALUES = ["trips", "duration_sum", "duration_n"]
MERGE_EVERY = 8  # row groups merged before the running total is re-aggregated


def main() -> int:
    pf = pq.ParquetFile(FLOWS)
    total_in = 0
    running, buffer = None, []

    def merge():
        nonlocal running, buffer
        frames = ([running] if running is not None else []) + buffer
        running = pd.concat(frames, ignore_index=True).groupby(KEYS, as_index=False)[VALUES].sum()
        buffer = []

    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i, columns=["weekday", "hour", "pu_zone", "do_zone", "split", "year"] + VALUES).to_pandas()
        total_in += int(df["trips"].sum())
        df["is_test"] = (df.pop("split") == "test").astype("int8")
        buffer.append(df.groupby(KEYS, as_index=False)[VALUES].sum())
        if len(buffer) == MERGE_EVERY:
            merge()
    if buffer:
        merge()

    # Sanity check: no trip lost or counted twice.
    assert int(running["trips"].sum()) == total_in, "trip count mismatch"
    running.to_parquet(OUT, index=False)
    print(f"Row groups read: {pf.num_row_groups}  |  trips: {total_in:,}  |  rows written: {len(running):,}  |  {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
