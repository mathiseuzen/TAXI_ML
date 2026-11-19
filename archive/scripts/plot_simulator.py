"""Plot the two baselines replayed in the simulator, by hour of day.

Usage: python scripts/plot_simulator.py
Reads reports/simulator_baselines_by_hour.csv (python scripts/run_simulator.py).
Writes reports/figures/simulator_baselines_by_hour.png: net income and trips per hour, train and test.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "reports" / "simulator_baselines_by_hour.csv"
OUT = ROOT / "reports" / "figures" / "simulator_baselines_by_hour.png"

STYLE = {  # same colours and markers as the per-trip baseline figure
    "B1 highest-demand zone": ("#0072B2", "o"),
    "B2 stay put": ("#E69F00", "s"),
}
PANELS = [("net_per_hour", "Net income (USD per taxi-hour)"), ("trips_per_hour", "Trips per taxi-hour")]
SPLITS = [("train", "2022-2024 parameters (in-sample)"), ("test", "2025-2026 parameters (test)")]


def main() -> None:
    df = pd.read_csv(CSV)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey="row")
    for r, (col, ylabel) in enumerate(PANELS):
        for c, (split, title) in enumerate(SPLITS):
            ax = axes[r, c]
            for policy, (color, marker) in STYLE.items():
                d = df[(df["split"] == split) & (df["policy"] == policy)].sort_values("hour")
                ax.plot(d["hour"], d[col], color=color, marker=marker, markersize=4, linewidth=2, label=policy)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("Hour of day")
            ax.set_xticks(range(0, 24, 2))
            ax.grid(axis="y", color="#dddddd", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Baselines in the simulator, by hour of day (3,000 taxis, 24 h episodes)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, dpi=150)
    print(f"Written: {OUT}")


if __name__ == "__main__":
    main()
