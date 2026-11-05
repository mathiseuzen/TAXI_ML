"""Average yellow-taxi pickups per hour of day, per zone and per year.

Usage: python scripts/plot_hourly_demand.py
Reads data/raw/ (never modified) and writes reports/figures/yellow_hourly_demand_heatmap.png
(zone x hour, one panel per year).
Values are average pickups per hour, per day, so months of different length are comparable.
"""
import calendar
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
TOP_N = 15
N_ZONES = 265  # TLC LocationIDs go from 1 to 265
INK, MUTED = "#1f2328", "#6e7781"


def hourly_average_by_year():
    """Return {year: array (N_ZONES+1, 24) of average pickups per hour per day}."""
    totals, days = {}, {}
    for path in sorted(RAW_DIR.glob("yellow_tripdata_*.parquet")):
        year, month = (int(p) for p in path.stem.split("_")[-1].split("-"))
        table = pq.read_table(path, columns=["tpep_pickup_datetime", "PULocationID"])
        ts = table["tpep_pickup_datetime"]
        # Keep only rows whose pickup falls in the file's own month (guards against bad timestamps).
        in_month = pc.and_(pc.equal(pc.year(ts), year), pc.equal(pc.month(ts), month))
        keep = pc.and_(pc.and_(in_month, pc.is_valid(table["PULocationID"])), pc.is_valid(ts))
        table = table.filter(keep)
        zone = table["PULocationID"].to_numpy().astype(np.int64)
        hour = pc.hour(table["tpep_pickup_datetime"]).to_numpy().astype(np.int64)
        flat = np.bincount(zone * 24 + hour, minlength=(N_ZONES + 1) * 24)
        totals[year] = totals.get(year, 0) + flat.reshape(N_ZONES + 1, 24)
        days[year] = days.get(year, 0) + calendar.monthrange(year, month)[1]
    return {y: totals[y] / days[y] for y in sorted(totals)}


def top_zones(averages):
    """Top N zones by average pickups over all years (same rows in every panel)."""
    overall = sum(a.sum(axis=1) for a in averages.values())
    overall[0] = 0  # 0 is not a valid zone
    return list(np.argsort(overall)[::-1][:TOP_N])


def zone_labels(zone_ids):
    zones = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    return [zones.get(int(z), str(z)) for z in zone_ids]


def plot_heatmap(averages, zone_ids, labels):
    years = list(averages)
    vmax = max(a[zone_ids].max() for a in averages.values())
    fig, axes = plt.subplots(1, len(years), figsize=(3.6 * len(years), 6.8), sharey=True)
    for ax, year in zip(axes, years):
        data = averages[year][zone_ids]
        im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(str(year), fontsize=12, color=INK, fontweight="bold", pad=10)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour of day", fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=9, color=INK)
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("Average pickups per hour (per day)", fontsize=9, color=MUTED)
    cbar.ax.tick_params(labelsize=8, colors=MUTED)
    fig.suptitle(
        f"When and where yellow taxis pick up passengers (top {TOP_N} zones), 2022 to 2026",
        fontsize=13, color=INK, x=0.01, ha="left", y=0.99,
    )
    fig.text(
        0.01, 0.005,
        "Same colour scale in all years. 2026 covers January to September. Source: NYC TLC.",
        fontsize=8, color=MUTED,
    )
    fig.savefig(FIG_DIR / "yellow_hourly_demand_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    averages = hourly_average_by_year()
    zone_ids = top_zones(averages)
    labels = zone_labels(zone_ids)
    plot_heatmap(averages, zone_ids, labels)
    print("Saved heatmap to", FIG_DIR)


if __name__ == "__main__":
    main()
