"""Average trip distance for each (pickup zone, dropoff zone) pair, from the training years.

Usage: python scripts/zone_pair_distance.py
Reads data/raw/yellow_tripdata_2022-*.parquet to 2024-*.parquet (never modified).
Writes data/processed/zone_pair_distance.parquet with columns pu_zone, do_zone, distance_mean, trips.

Used as the empty-travel distance between two zones (proxy: loaded trips between the same pair).
Trips with non-positive distance, or with a pickup or dropoff in an excluded zone, are ignored.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "zone_pair_distance.parquet"

EXCLUDED_ZONES = [1, 264, 265]
TRAIN_YEARS = (2022, 2023, 2024)


def pair_sums(path: Path) -> pd.DataFrame:
    t = pq.read_table(path, columns=["PULocationID", "DOLocationID", "trip_distance"])
    keep = pc.and_(pc.greater(t["trip_distance"], 0), pc.is_valid(t["trip_distance"]))
    t = t.filter(keep)
    df = pd.DataFrame(
        {
            "pu_zone": t["PULocationID"].to_numpy().astype(np.int32),
            "do_zone": t["DOLocationID"].to_numpy().astype(np.int32),
            "distance": t["trip_distance"].to_numpy(),
        }
    )
    df = df[~df["pu_zone"].isin(EXCLUDED_ZONES) & ~df["do_zone"].isin(EXCLUDED_ZONES)]
    return df.groupby(["pu_zone", "do_zone"]).agg(dist_sum=("distance", "sum"), trips=("distance", "size")).reset_index()


def main() -> int:
    files = [p for p in sorted(RAW_DIR.glob("yellow_tripdata_*.parquet"))
             if int(p.stem.split("_")[-1][:4]) in TRAIN_YEARS]
    if not files:
        print("No training yellow files found in data/raw/.")
        return 1

    parts = [pair_sums(p) for p in files]
    total = pd.concat(parts).groupby(["pu_zone", "do_zone"], as_index=False)[["dist_sum", "trips"]].sum()
    total["distance_mean"] = total["dist_sum"] / total["trips"]
    out = total[["pu_zone", "do_zone", "distance_mean", "trips"]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"Pairs: {len(out):,}  |  zones: {out['pu_zone'].nunique()}  |  written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
