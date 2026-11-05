"""Compare two baselines on the test period (2025-2026), in USD of expected net income per trip.

Usage: python scripts/baselines.py
Reads data/processed/yellow_demand_hourly.parquet and data/processed/zone_pair_distance.parquet.
Writes reports/baseline_comparison_by_slot.csv and reports/figures/baselines_comparison.png.

B1 highest-demand zone: for each weekday and hour, go to the zone with the most trips per day in 2022-2024.
   Net = fare of that zone - expected empty-travel cost from the origin.
B2 stay-put: the taxi stays in its origin zone. Net = expected fare of the origin zone, no cost.
Origin: a zone drawn from the pickup share of the slot in the test period.
Fares: 2022-2024 average per (weekday, hour, zone). Distances: 2022-2024 pair averages.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEMAND = ROOT / "data" / "processed" / "yellow_demand_hourly.parquet"
PAIRS = ROOT / "data" / "processed" / "zone_pair_distance.parquet"
OUT_CSV = ROOT / "reports" / "baseline_comparison_by_slot.csv"
OUT_FIG = ROOT / "reports" / "figures" / "baselines_comparison.png"

COST_PER_KM = 8 / 100  # team assumption: 8 USD per 100 km of empty travel
KM_PER_MILE = 1.609344  # TLC trip_distance is in miles


def per_day(df: pd.DataFrame) -> pd.Series:
    """Mean trips per day for each (weekday, hour, zone), counting days with no trip as 0."""
    days = df.groupby("weekday")["pickup_date"].nunique()
    total = df.groupby(["weekday", "hour", "pu_zone"])["trips"].sum()
    return total / total.index.get_level_values("weekday").map(days).to_numpy()


def main() -> None:
    demand = pd.read_parquet(
        DEMAND, columns=["pickup_date", "hour", "weekday", "pu_zone", "trips", "fare_sum", "fare_n", "split"]
    )
    train = demand[demand["split"] == "train"]
    test = demand[demand["split"] == "test"]

    zones = sorted(demand["pu_zone"].unique())
    train_day = per_day(train)
    test_day = per_day(test)

    fare_g = train.groupby(["weekday", "hour", "pu_zone"])[["fare_sum", "fare_n"]].sum()
    overall_fare = train["fare_sum"].sum() / train["fare_n"].sum()
    fare = (fare_g["fare_sum"] / fare_g["fare_n"]).fillna(overall_fare)

    # Distance matrix in km; diagonal = 0 (no travel); missing pairs stay NaN.
    pairs = pd.read_parquet(PAIRS)
    dist = pairs.pivot(index="pu_zone", columns="do_zone", values="distance_mean") * KM_PER_MILE
    dist = dist.reindex(index=zones, columns=zones)
    np.fill_diagonal(dist.values, 0.0)
    dist_v = dist.to_numpy()

    rows = []
    for (w, h), _ in train_day.groupby(level=["weekday", "hour"]):
        r_train = train_day.loc[(w, h)].reindex(zones, fill_value=0.0)
        r_test = test_day.loc[(w, h)].reindex(zones, fill_value=0.0)
        f = fare.loc[(w, h)].reindex(zones).fillna(overall_fare).to_numpy()
        if r_test.sum() == 0:
            continue

        j = int(np.argmax(r_train.to_numpy()))
        p = r_test.to_numpy() / r_test.sum()

        d = dist_v[:, j]
        known = ~np.isnan(d) & (p > 0)
        missing_share = p[(p > 0) & np.isnan(d)].sum()
        cost = (p[known] * d[known]).sum() / p[known].sum() * COST_PER_KM if known.any() else np.nan

        b1_net = f[j] - cost
        b2_net = float((p * f).sum())
        rows.append(
            {
                "weekday": w,
                "hour": h,
                "best_zone": zones[j],
                "fare_best_zone": f[j],
                "travel_cost_b1": cost,
                "net_b1": b1_net,
                "net_b2": b2_net,
                "missing_distance_share": missing_share,
            }
        )

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    by_hour = out.groupby("hour")[["net_b1", "net_b2"]].mean()
    OUT_FIG.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(by_hour.index, by_hour["net_b1"], color="#0072B2", linewidth=2.2,
            marker="o", markersize=5, label="B1: go to highest-demand zone (net of travel cost)")
    ax.plot(by_hour.index, by_hour["net_b2"], color="#E69F00", linewidth=2.2,
            marker="s", markersize=5, label="B2: stay put")
    ax.set_xlabel("Hour of pickup")
    ax.set_ylabel("Expected net USD per trip")
    ax.set_xticks(range(0, 24, 2))
    ax.set_title("Baselines on test period 2025-2026, averaged over weekdays")
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)

    diff = out["net_b1"] - out["net_b2"]
    print(f"Slots: {len(out)}")
    print(f"Mean net B1: {out['net_b1'].mean():.2f} USD | Mean net B2: {out['net_b2'].mean():.2f} USD")
    print(f"Mean difference B1 - B2: {diff.mean():.2f} USD (slot std {diff.std():.2f})")
    print(f"Share of slots where B1 > B2: {(diff > 0).mean():.1%}")
    print(f"Mean share of origin pickups with unknown distance: {out['missing_distance_share'].mean():.2%}")
    print(f"Written: {OUT_CSV} and {OUT_FIG}")


if __name__ == "__main__":
    main()
