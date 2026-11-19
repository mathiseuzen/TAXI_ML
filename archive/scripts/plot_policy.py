"""Charts of the learned policy: income by hour, when and where it moves, and sensitivity to the assumptions.

Usage: python scripts/plot_policy.py   (after scripts/run_policy.py and scripts/run_sensitivity.py)
Writes reports/figures/policy_vs_baselines_by_hour.png, policy_where_when.png and policy_sensitivity.png.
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

STYLE = {  # blue and orange as in the earlier figures; green added for the policy
    "B1 highest-demand zone": ("#0072B2", "o"),
    "B2 stay put": ("#E69F00", "s"),
    "Q-learning policy": ("#009E73", "^"),
}
from run_sensitivity import BASE  # noqa: E402

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def clean(ax):
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def by_hour() -> None:
    df = pd.read_csv(REPORTS / "policy_by_hour.csv")
    panels = [("net_per_hour", "Net income (USD per taxi-hour)"), ("trips_per_hour", "Trips per taxi-hour")]
    splits = [("train", "2022-2024 parameters (in-sample)"), ("test", "2025-2026 parameters (test)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey="row")
    for r, (col, ylabel) in enumerate(panels):
        for c, (split, title) in enumerate(splits):
            ax = axes[r, c]
            for policy, (color, marker) in STYLE.items():
                d = df[(df["split"] == split) & (df["policy"] == policy)].sort_values("hour")
                ax.plot(d["hour"], d[col], color=color, marker=marker, markersize=4,
                        linewidth=2.6 if "Q-" in policy else 1.8, label=policy)
            ax.set_title(title) if r == 0 else ax.set_xlabel("Hour of day")
            if c == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(range(0, 24, 2))
            clean(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Learned policy against the two baselines, by hour of day (3 x 3,000 taxis, 24 h episodes)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGS / "policy_vs_baselines_by_hour.png", dpi=150)


def where_when() -> None:
    rec = pd.read_csv(REPORTS / "policy_recommendations.csv")
    rec["moved_weight"] = rec["weight_test"] * rec["move"]
    grid = rec.groupby(["weekday", "hour"])["moved_weight"].sum().unstack()  # share of taxis that move

    moves = rec[rec["move"]].groupby("target_zone")["moved_weight"].sum()
    top = (moves / moves.sum()).sort_values(ascending=False).head(10)[::-1]
    names = pd.read_csv(LOOKUP).set_index("LocationID")
    labels = [f"{names.loc[z, 'Zone']} ({names.loc[z, 'Borough']})" for z in top.index]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    im = a1.imshow(grid.to_numpy(), aspect="auto", cmap="Blues", vmin=0)
    a1.set_yticks(range(7), DAYS)
    a1.set_xticks(range(0, 24, 2), range(0, 24, 2))
    a1.set_xlabel("Hour of day")
    a1.set_title("When: share of idle taxis the policy sends elsewhere")
    fig.colorbar(im, ax=a1, label="Share of taxis (weighted by 2025-2026 pickups)")
    a2.barh(labels, top.to_numpy() * 100, color="#009E73")
    a2.set_xlabel("Share of all moves (%)")
    a2.set_title("Where: ten most frequent destinations")
    clean(a2)
    a2.grid(axis="x", color="#dddddd", linewidth=0.8)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGS / "policy_where_when.png", dpi=150)


def sensitivity() -> None:
    df = pd.read_csv(REPORTS / "sensitivity.csv")
    df = df[df["split"] == "test"]
    groups = [("trips_target", "Trips per hour of a taxi that stays put"),
              ("cost_per_100km", "Empty-travel cost (USD per 100 km)"),
              ("neighbors", "Neighbouring zones the policy can reach"),
              ("lambda_cap", "Cap on pickups per hour for one taxi")]
    base = BASE
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=True)
    base_key = repr(sorted(base.items()))  # the base case is stored once, under the first group
    for ax, (group, title) in zip(axes, groups):
        d = df[df["group"] == group]
        if group != "trips_target":
            d = pd.concat([d, df[df["setting"] == base_key].assign(group=group, value=base[group])])
        values = sorted(d["value"].unique())
        width = 0.26
        for j, (policy, (color, _)) in enumerate(STYLE.items()):
            y = [d[(d["value"] == v) & (d["policy"] == policy)]["net_per_hour"].iloc[0] for v in values]
            ax.bar(np.arange(len(values)) + (j - 1) * width, y, width, color=color, label=policy)
        ax.set_xticks(range(len(values)), [
            ("none" if np.isinf(v) else f"{v:g}") + (" (base)" if v == base[group] else "") for v in values])
        ax.set_xlabel(title)
        clean(ax)
    axes[0].set_ylabel("Net income, 2025-2026 parameters (USD per taxi-hour)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Sensitivity of the three policies to the assumptions, one assumption changed at a time")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGS / "policy_sensitivity.png", dpi=150)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    by_hour()
    where_when()
    if (REPORTS / "sensitivity.csv").exists():
        sensitivity()
    print(f"Written to {FIGS}")
