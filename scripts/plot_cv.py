"""Charts of the cross-validation: learned policy against the two baselines, with the fixed parameters beside each.

Usage: python scripts/plot_cv.py   (after scripts/run_cv.py)
Writes reports/figures/cv_empty_share.png, cv_by_hour.png and cv_served.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fleet  # noqa: E402
import run_cv as cv  # noqa: E402
import simulator as sim  # noqa: E402

REPORTS = cv.REPORTS
FIGS = REPORTS / "figures"
ORDER = [cv.B2, cv.B1, cv.LEARNED]
COLOR = {cv.B2: "#E69F00", cv.B1: "#7f7f7f", cv.LEARNED: "#009E73"}
GAMMA = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]

FIXED = (
    "FIXED PARAMETERS\n"
    f"- Empty-travel cost (fuel): {sim.COST_PER_KM * 100:.1f} USD per 100 km\n"
    f"  = {sim.COST_PER_KM:.3f} USD/km (fuel, 0.10-0.15 range)\n"
    "- Fleet: taxis on duty by weekday, hour\n"
    "  and year, from the TLC monthly report\n"
    "  (2,200 to 3,100 on average, more at\n"
    "  rush hour, fewer at night)\n"
    f"- Targets: stay or {sim.N_NEIGHBORS} nearest zones\n"
    f"- Decision: at each trip end and each hour\n"
    f"- Discount: {GAMMA} per hour\n"
    f"- Learning: {cv.EPISODES} weeks simulated,\n"
    "  random actions 30 % -> 5 %\n"
    f"- Evaluation: {cv.EVAL_EPS:.0%} random actions,\n"
    f"  mean of {cv.N_SEEDS} runs\n"
    "- Reward: hours with a client\n"
    "  (so empty time is cut)\n\n"
    "INFORMATION USED\n"
    "- Learned policy: weekday, hour, zone,\n"
    "  and how crowded its zone is\n"
    f"  (other idle taxis per client, {len(fleet.CROWD_EDGES) + 1} bins);\n"
    "  learned from past pickups, fares,\n"
    "  trip times and distances\n"
    "- B1: most pickups at this weekday\n"
    "  and hour (no crowd)\n"
    "- B2: nothing, the taxi waits\n"
    "- Not used: weather, traffic, events,\n"
    "  real fuel price, driver income\n\n"
    "CROSS-VALIDATION\n"
    "- val 20XX: learn on the two other\n"
    "  years of 2022-2024, run on 20XX\n"
    "- test: learn on 2022-2024, run on\n"
    "  2025-2026 (never used to choose)"
)


def frame(title, summary_note=""):
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_axes([0.06, 0.13, 0.55, 0.74])
    fig.text(0.65, 0.5, FIXED, va="center", fontsize=8.8, family="monospace",
             bbox={"facecolor": "#f4f4f4", "edgecolor": "#cccccc", "pad": 8})
    ax.set_title(title, fontsize=11.5, loc="left")
    ax.grid(axis="y", color="#dddddd")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def bars(ax, s, col, fmt):
    folds = list(dict.fromkeys(s["fold"]))
    x, w = np.arange(len(folds)), 0.26
    for i, p in enumerate(ORDER):
        v = s[s["policy"] == p].set_index("fold").loc[folds, col].to_numpy()
        ax.bar(x + (i - 1) * w, v, w, color=COLOR[p], label=p)
        for xi, vi in zip(x + (i - 1) * w, v):
            ax.text(xi, vi, fmt.format(vi), ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, folds)
    ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.07))


def main() -> None:
    s = pd.read_csv(REPORTS / "cv_summary.csv")
    h = pd.read_csv(REPORTS / "cv_by_hour.csv")
    FIGS.mkdir(parents=True, exist_ok=True)

    fig, ax = frame("Share of the time without a client (lower is better)")
    bars(ax, s, "empty_share", "{:.3f}")
    ax.set_ylim(0, 1.05)
    fig.savefig(FIGS / "cv_empty_share.png", dpi=150)

    fig, ax = frame("Test 2025-2026: share of the time without a client, by hour of day")
    for p in ORDER:
        d = h[(h["fold"] == "test 2025-2026") & (h["policy"] == p)]
        ax.plot(d["hour"], d["empty_share"], color=COLOR[p], linewidth=2.2, label=p)
    ax.set_xlabel("Hour of day")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIGS / "cv_by_hour.png", dpi=150)

    fig, ax = frame("Share of the observed pickups served (higher is better)")
    bars(ax, s, "served_share", "{:.2f}")
    ax.set_ylim(0, 1.05)
    fig.savefig(FIGS / "cv_served.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
