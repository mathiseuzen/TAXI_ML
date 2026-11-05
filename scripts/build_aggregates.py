"""Clean the raw yellow-taxi files and aggregate pickups by date, hour and zone.

Usage: python scripts/build_aggregates.py
Reads data/raw/ (never modified) and writes data/processed/yellow_demand_hourly.parquet.
The rules are documented in docs/methodology/01-data-cleaning.md and 02-features.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "yellow_demand_hourly.parquet"
OUT_FLOWS = ROOT / "data" / "processed" / "yellow_flows_hourly.parquet"

EXCLUDED_ZONES = [1, 264, 265]  # Newark, Unknown, Outside of NYC (see 01-data-cleaning.md)
TRAIN_YEARS = (2022, 2023, 2024)  # test = 2025 and 2026
COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
]


def clean_file(path, year, month):
    """Return (aggregated DataFrame, dict of counts removed per rule) for one monthly file."""
    t = pq.read_table(path, columns=COLUMNS)
    report = {"rows_read": t.num_rows}

    ts = t["tpep_pickup_datetime"]
    drop_ts = pc.invert(pc.and_(pc.equal(pc.year(ts), year), pc.equal(pc.month(ts), month)))
    report["outside_month"] = pc.sum(pc.cast(drop_ts, "int64")).as_py() or 0
    t = t.filter(pc.invert(drop_ts))

    excluded = np.isin(t["PULocationID"].to_numpy(), EXCLUDED_ZONES)
    report["excluded_pickup_zone"] = int(excluded.sum())
    t = t.filter(pa.array(~excluded))

    duration = pc.subtract(t["tpep_dropoff_datetime"], t["tpep_pickup_datetime"])
    bad_duration = pc.less_equal(pc.cast(duration, "int64"), 0)
    report["duration_not_positive"] = int(pc.sum(pc.cast(bad_duration, "int64")).as_py() or 0)
    t = t.filter(pc.invert(bad_duration))

    df = pd.DataFrame(
        {
            "pickup_ts": t["tpep_pickup_datetime"].to_pandas(),
            "pu_zone": t["PULocationID"].to_numpy().astype(np.int32),
            "do_zone": t["DOLocationID"].to_numpy().astype(np.int32),
            "distance": t["trip_distance"].to_numpy(),
            "fare": t["fare_amount"].to_numpy(),
        }
    )

    # Zero or negative distance/fare: keep the trip for demand, blank the value (see 01-data-cleaning.md).
    report["distance_not_positive"] = int((df["distance"] <= 0).sum())
    report["fare_not_positive"] = int((df["fare"] <= 0).sum())
    df.loc[df["distance"] <= 0, "distance"] = np.nan
    df.loc[df["fare"] <= 0, "fare"] = np.nan

    # Dropoff in an excluded zone: keep the trip, blank the dropoff zone.
    df.loc[df["do_zone"].isin(EXCLUDED_ZONES), "do_zone"] = -1

    df["pickup_date"] = df["pickup_ts"].dt.date
    df["hour"] = df["pickup_ts"].dt.hour.astype(np.int8)
    df["weekday"] = df["pickup_ts"].dt.dayofweek.astype(np.int8)  # 0 = Monday
    report["rows_kept"] = len(df)

    # Flows: pickup zone -> dropoff zone per slot. Same rows as the demand table, one more key.
    flows = (
        df.groupby(["pickup_date", "hour", "weekday", "pu_zone", "do_zone"], sort=False)
        .size()
        .reset_index(name="trips")
    )

    agg = (
        df.groupby(["pickup_date", "hour", "weekday", "pu_zone"], sort=False)
        .agg(
            trips=("pu_zone", "size"),
            fare_sum=("fare", "sum"),
            fare_n=("fare", "count"),
            distance_sum=("distance", "sum"),
            distance_n=("distance", "count"),
        )
        .reset_index()
    )
    return agg, flows, report


def add_year_split(table):
    table["year"] = pd.to_datetime(table["pickup_date"]).dt.year.astype(np.int16)
    table["split"] = np.where(table["year"].isin(TRAIN_YEARS), "train", "test")
    table["pickup_date"] = pd.to_datetime(table["pickup_date"])
    return table


def main():
    files = sorted(RAW_DIR.glob("yellow_tripdata_*.parquet"))
    if not files:
        print("No yellow files found in data/raw/. Run scripts/download_data.py first.")
        return 1

    pieces, flow_pieces, totals = [], [], {}
    for path in files:
        year, month = (int(p) for p in path.stem.split("_")[-1].split("-"))
        agg, flows, report = clean_file(path, year, month)
        pieces.append(agg)
        flow_pieces.append(flows)
        for key, value in report.items():
            totals[key] = totals.get(key, 0) + value
        print(f"{path.name}: {report['rows_kept']:,} trips kept")

    table = add_year_split(pd.concat(pieces, ignore_index=True))
    flows = add_year_split(pd.concat(flow_pieces, ignore_index=True))

    # Sanity check: every kept trip is counted exactly once, in both tables.
    kept = totals["rows_read"] - totals["outside_month"] \
        - totals["excluded_pickup_zone"] - totals["duration_not_positive"]
    assert int(table["trips"].sum()) == kept, "trip count mismatch"
    assert int(flows["trips"].sum()) == kept, "flow trip count mismatch"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    flows.to_parquet(OUT_FLOWS, index=False)

    print("\nRows removed or changed, all files:")
    for key in ["rows_read", "outside_month", "excluded_pickup_zone", "duration_not_positive",
                "distance_not_positive", "fare_not_positive"]:
        print(f"  {key:24s} {totals[key]:>14,}")
    print(f"\nSaved {len(table):,} rows to {OUT}")
    print(f"Saved {len(flows):,} rows to {OUT_FLOWS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
