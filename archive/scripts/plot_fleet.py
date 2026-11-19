"""Charts of the fleet runs: income by hour, where the taxis wait, convergence, and the effect of the demand level.

Usage: python scripts/plot_fleet.py   (after scripts/run_fleet.py)
Writes reports/figures/fleet_vs_baselines_by_hour.png, fleet_distribution.png and fleet_summary.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
LOOKUP = ROOT / "data" / "raw" / "taxi_zone_lookup.csv"

STYLE = {  # colour-blind safe palette; the equilibrium policy keeps the green of the earlier figures
    "B1 highest-demand zone": ("#0072B2", "o"),
    "B2 stay put": ("#E69F00", "s"),
    "Policy learned for one taxi": ("#D55E00", "D"),
    "Fleet policy (greedy)": ("#CC79A7", "v"),
    "Fleet policy (equilibrium)": ("#009E73", "^"),
}
MAIN = "Fleet policy (equilibrium)"


def clean(ax, axis="y"):
    ax.grid(axis=axis, color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def by_hour() -> None:
    df = pd.read_csv(REPORTS / "fleet_by_hour.csv")
    panels = [("net_per_hour", "Net income (USD per taxi-hour)"), ("trips_per_hour", "Trips per taxi-hour")]
    splits = [("train", "2022-2024 parameters (in-sample)"), ("test", "2025-2026 parameters (test)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey="row")
    for r, (col, ylabel) in enumerate(panels):
        for c, (split, title) in enumerate(splits):
            ax = axes[r, c]
            for policy, (color, marker) in STYLE.items():
                d = df[(df["split"] == split) & (df["policy"] == policy)].sort_values("hour")
                ax.plot(d["hour"], d[col], color=color, marker=marker, markersize=4,
                        linewidth=2.6 if policy == MAIN else 1.6, label=policy)
            ax.set_title(title) if r == 0 else ax.set_xlabel("Hour of day")
            if c == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(range(0, 24, 2))
            clean(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("A fleet of 1,000 taxis sharing the demand: the policies by hour of day")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGS / "fleet_vs_baselines_by_hour.png", dpi=150)


def distribution() -> None:
    occ = pd.read_csv(REPORTS / "fleet_occupancy.csv")
    names = pd.read_csv(LOOKUP).set_index("LocationID")
    top = occ.sort_values("demand_share", ascending=False).head(15)[::-1]
    labels = [f"{names.loc[z, 'Zone']} ({names.loc[z, 'Borough'][:3]})" for z in top["zone"]]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(top["demand_share"] * 100, y, marker="|", s=300, color="black", linewidths=2, label="Share of demand")
    for policy, (color, marker) in STYLE.items():
        ax.scatter(top[policy] * 100, y, marker=marker, s=45, color=color, label=policy, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Share of the idle taxis (%) / share of the demand (%), 2025-2026 parameters")
    ax.set_title("Where the fleet waits, in the 15 zones with the most demand")
    ax.legend(frameon=False, loc="lower right")
    clean(ax, "x")
    fig.tight_layout()
    fig.savefig(FIGS / "fleet_distribution.png", dpi=150)


def summary() -> None:
    train = pd.read_csv(REPORTS / "fleet_training.csv")
    s = pd.read_csv(REPORTS / "fleet_summary.csv")
    s = s[s["split"] == "test"]
    targets = sorted(s["target"].unique())
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    a1.plot(train["iteration"], train["net_per_hour"], color=STYLE[MAIN][0], marker="^", linewidth=2.2)
    a1.set_xlabel("Iteration")
    a1.set_ylabel("Net income, train parameters (USD per taxi-hour)")
    a1.set_title("The equilibrium learning: income of the fleet")
    a2.plot(train["iteration"], train["occupancy_change"], color="#555555", marker="o", linewidth=2.2)
    a2.set_xlabel("Iteration")
    a2.set_ylabel("Mean change in idle taxis per zone, weekday and hour")
    a2.set_title("The equilibrium learning: does the fleet settle?")
    width = 0.16
    for j, (policy, (color, _)) in enumerate(STYLE.items()):
        y = [s[(s["target"] == t) & (s["policy"] == policy)]["net_per_hour"].iloc[0] for t in targets]
        a3.bar(np.arange(len(targets)) + (j - 2) * width, y, width, color=color, label=policy)
    a3.set_xticks(range(len(targets)), [f"{t:g}" + (" (base)" if t == 2 else "") for t in targets])
    a3.set_xlabel("Trips per hour of a fleet that never moves (higher = more demand per taxi)")
    a3.set_ylabel("Net income, 2025-2026 parameters (USD per taxi-hour)")
    a3.set_title("Effect of the demand level")
    for ax in (a1, a2, a3):
        clean(ax)
    handles, labels = a3.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGS / "fleet_summary.png", dpi=150)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    by_hour()
    distribution()
    summary()
    print(f"Written to {FIGS}")
