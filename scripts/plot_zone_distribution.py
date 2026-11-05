"""Share of yellow-taxi pickups per TLC zone, one panel per year, on a shared scale.

Usage: python scripts/plot_zone_distribution.py
Reads data/raw/ (never modified) and writes reports/figures/yellow_pickups_by_zone.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "figures" / "yellow_pickups_by_zone.png"
TOP_N = 15
N_ZONES = 265  # TLC LocationIDs go from 1 to 265


def pickups_per_zone_by_year():
    """Return {year: array of pickup counts indexed by LocationID}."""
    counts = {}
    for path in sorted(RAW_DIR.glob("yellow_tripdata_*.parquet")):
        year = int(path.stem.split("_")[-1][:4])
        ids = pq.read_table(path, columns=["PULocationID"]).column("PULocationID")
        ids = pc.drop_null(ids).to_numpy().astype(np.int64)
        counts.setdefault(year, np.zeros(N_ZONES + 1, dtype=np.int64))
        counts[year] += np.bincount(ids, minlength=N_ZONES + 1)[: N_ZONES + 1]
    return counts


def main():
    counts = pickups_per_zone_by_year()
    years = sorted(counts)
    zones = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv").set_index("LocationID")["Zone"]

    shares = pd.DataFrame(
        {y: counts[y] / counts[y].sum() * 100 for y in years}
    )
    shares.index.name = "LocationID"
    shares = shares.drop(index=0, errors="ignore")  # 0 is not a valid zone

    # Same zones in every panel: the top N by overall share across all years.
    top = shares.sum(axis=1).nlargest(TOP_N).index
    table = shares.loc[top].iloc[::-1]  # reversed so the largest bar sits on top
    labels = [zones.get(i, str(i)) for i in table.index]

    fig, axes = plt.subplots(1, len(years), figsize=(3.2 * len(years), 6.5), sharey=True, sharex=True)
    ink, muted, bar = "#1f2328", "#6e7781", "#2b6cb0"
    x_max = table.values.max() * 1.15

    for ax, year in zip(axes, years):
        values = table[year].values
        ax.barh(range(len(values)), values, height=0.7, color=bar)
        for i, v in enumerate(values):
            ax.text(v + x_max * 0.02, i, f"{v:.1f}", va="center", fontsize=8, color=ink)
        ax.set_title(str(year), fontsize=12, color=ink, pad=10, fontweight="bold")
        ax.set_xlim(0, x_max)
        ax.set_xlabel("% of pickups", fontsize=9, color=muted)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#eaeef2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8)

    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=9, color=ink)

    fig.suptitle(
        f"Share of yellow taxi pickups by zone (top {TOP_N}), 2022 to 2026",
        fontsize=13, color=ink, x=0.01, ha="left", y=0.99,
    )
    fig.text(
        0.01, 0.005,
        "Share of each year's pickups. Same scale across all years. Source: NYC TLC. 2026 covers January to September.",
        fontsize=8, color=muted,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
