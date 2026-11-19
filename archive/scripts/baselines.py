"""Compare two baselines by year, in USD of expected net income per trip.

Usage: python scripts/baselines.py
Reads data/processed/yellow_demand_hourly.parquet and data/processed/zone_pair_distance.parquet.
Writes reports/baseline_comparison_by_slot.csv (one row per year and slot) and
reports/figures/baselines_comparison_by_year.png (one panel per year).

B1 highest-demand zone: for each weekday and hour, go to the zone with the most trips per day in 2022-2024.
   Net = fare of that zone - expected empty-travel cost from the origin.
B2 stay-put: the taxi stays in its origin zone. Net = expected fare of the origin zone, no cost.
Origin: a zone drawn from the pickup share of the slot in the year being evaluated.
Choice and fares use 2022-2024 only. Years 2022-2024 are therefore in-sample; 2025-2026 are the test period.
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
OUT_FIG = ROOT / "reports" / "figures" / "baselines_comparison_by_year.png"

COST_PER_KM = 8 / 100  # team assumption: 8 USD per 100 km of empty travel
KM_PER_MILE = 1.609344  # TLC trip_distance is in miles
TRAIN_YEARS = (2022, 2023, 2024)
YEARS = (2022, 2023, 2024, 2025, 2026)


def per_day(df: pd.DataFrame) -> pd.Series:
    """Mean trips per day for each (weekday, hour, zone), counting days with no trip as 0."""
    days = df.groupby("weekday")["pickup_date"].nunique()
    total = df.groupby(["weekday", "hour", "pu_zone"])["trips"].sum()
    return total / total.index.get_level_values("weekday").map(days).to_numpy()


def main() -> None:
    demand = pd.read_parquet(
        DEMAND,
        columns=["pickup_date", "hour", "weekday", "pu_zone", "trips", "fare_sum", "fare_n", "year"],
    )
    train = demand[demand["year"].isin(TRAIN_YEARS)]

    zones = sorted(demand["pu_zone"].unique())
    train_day = per_day(train)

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
    for year in YEARS:
        origin_day = per_day(demand[demand["year"] == year])
        for (w, h), _ in origin_day.groupby(level=["weekday", "hour"]):
            r_train = train_day.loc[(w, h)].reindex(zones, fill_value=0.0)
            r_origin = origin_day.loc[(w, h)].reindex(zones, fill_value=0.0)
            f = fare.loc[(w, h)].reindex(zones).fillna(overall_fare).to_numpy()
            if r_origin.sum() == 0:
                continue

            j = int(np.argmax(r_train.to_numpy()))
            p = r_origin.to_numpy() / r_origin.sum()

            d = dist_v[:, j]
            known = ~np.isnan(d) & (p > 0)
            missing_share = p[(p > 0) & np.isnan(d)].sum()
            cost = (p[known] * d[known]).sum() / p[known].sum() * COST_PER_KM if known.any() else np.nan

            rows.append(
                {
                    "year": year,
                    "weekday": w,
                    "hour": h,
                    "best_zone": zones[j],
                    "fare_best_zone": f[j],
                    "travel_cost_b1": cost,
                    "net_b1": f[j] - cost,
                    "net_b2": float((p * f).sum()),
                    "missing_distance_share": missing_share,
                }
            )

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    OUT_FIG.parent.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(YEARS), figsize=(16, 4.6), sharey=True)
    for ax, year in zip(axes, YEARS):
        by_hour = out[out["year"] == year].groupby("hour")[["net_b1", "net_b2"]].mean()
        ax.plot(by_hour.index, by_hour["net_b1"], color="#0072B2", linewidth=2.2,
                marker="o", markersize=4, label="B1: highest-demand zone, net of travel cost")
        ax.plot(by_hour.index, by_hour["net_b2"], color="#E69F00", linewidth=2.2,
                marker="s", markersize=4, label="B2: stay put")
        tag = "in-sample" if year in TRAIN_YEARS else "test"
        ax.set_title(f"{year} ({tag})")
        ax.set_xticks(range(0, 24, 4))
        ax.set_xlabel("Hour of pickup")
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Expected net USD per trip")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Baselines by year: expected net USD per trip, averaged over weekdays", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150, bbox_inches="tight")

    print(f"{'year':>6} {'B1 net':>8} {'B2 net':>8} {'B1-B2':>7} {'B1>B2':>7} {'missing':>8}")
    for year in YEARS:
        sub = out[out["year"] == year]
        diff = sub["net_b1"] - sub["net_b2"]
        print(f"{year:>6} {sub['net_b1'].mean():8.2f} {sub['net_b2'].mean():8.2f} "
              f"{diff.mean():7.2f} {(diff > 0).mean():7.1%} {sub['missing_distance_share'].mean():8.2%}")
    print(f"Written: {OUT_CSV} and {OUT_FIG}")


if __name__ == "__main__":
    main()
