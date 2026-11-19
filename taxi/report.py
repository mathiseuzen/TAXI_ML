"""Figures from the outputs of taxi.train and taxi.evaluate.

Usage: python -m taxi.report [--split test]
Writes to TAXI_OUT/figures: empty_by_hour_<split>.png, summary_<split>.png, training.png.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import OUT

COLORS = {"B0 stay": "#2a78d6", "B1 hotspot": "#eb6834", "B2 balance": "#1baf7a", "DQN": "#eda100"}  # fixed order
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def by_hour(split, fig_dir):
    d = pd.read_csv(OUT / f"eval_{split}_by_hour.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, g in d.groupby("policy", sort=False):
        c = COLORS.get(name, MUTED)
        ax.plot(g.hour, g.empty_share, color=c, lw=2, marker="o", ms=4, label=name)
    _style(ax)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("hour of the day", color=INK)
    ax.set_ylabel("share of on-duty time without a client", color=INK)
    ax.set_title(f"Empty time by hour, {split} days (lower is better)", color=INK, loc="left", pad=28)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)  # above the plot, off the lines
    fig.tight_layout()
    fig.savefig(fig_dir / f"empty_by_hour_{split}.png", dpi=150)
    plt.close(fig)


def summary(split, fig_dir):
    s = pd.read_csv(OUT / f"eval_{split}_summary.csv")
    s = s[s.fleet == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in ((axes[0], "empty_share", "Empty share (lower is better)"),
                           (axes[1], "served_share", "Clients served (higher is better)")):
        y = range(len(s))
        ax.barh(y, s[col], color=[COLORS.get(p, MUTED) for p in s.policy], height=0.6, edgecolor="white", linewidth=2)
        for i, v in zip(y, s[col]):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center", color=INK, fontsize=9)
        ax.set_yticks(list(y), s.policy, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_title(title, color=INK, loc="left")
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Whole fleet (yellow + green), {split} days", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / f"summary_{split}.png", dpi=150)
    plt.close(fig)


def training(fig_dir):
    p = OUT / "train_log.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(d.day, d.train_empty.rolling(10, min_periods=1).mean(), color=COLORS["B0 stay"], lw=2,
            label="training days (10-day mean, with random moves)")
    v = d.dropna(subset=["val_empty"])
    ax.plot(v.day, v.val_empty, color=COLORS["DQN"], lw=2, marker="o", ms=5, label="validation days (2024, greedy)")
    _style(ax)
    ax.set_xlabel("simulated training day", color=INK)
    ax.set_ylabel("empty share", color=INK)
    ax.set_title("Learning curve of the DQN", color=INK, loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "training.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    by_hour(a.split, fig_dir)
    summary(a.split, fig_dir)
    training(fig_dir)
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()
