"""Figures of the final report (report/main.tex), drawn from the CSVs in TAXI_OUT. A missing CSV skips its figure.

Usage: python -m taxi.report [--out report/figures] [--split test]
Writes (PNG, 200 dpi):
  policies.png      empty share and served share per policy (whole fleet), and the paired difference vs B2 with its
                    95 % interval (eval_<split>_summary.csv, eval_<split>_paired.csv; run 1: noise_<split>_summary.csv)
  empty_by_hour.png empty share by hour per policy (eval_<split>_by_hour.csv)
  learning.png      validation curves of the DQN seeds (train_log_seed*.csv, run 1: train_log.csv) and of ES (es_log.csv)
  sensitivity.png   each policy - B2 under other simulator settings (sensitivity_<split>_summary.csv)
  zones.png         mean daily pickups per zone, from the compact tables (data/processed)
Policy names come from the CSVs; each known name keeps one colour in every figure, unknown names are grey.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA, OUT

# fixed colour per policy (validated categorical order); unknown names fall back to grey
COLORS = {"B0 stay": "#257de0", "B1 hotspot": "#f47230", "B2 balance": "#00b894", "B3 flow": "#ec4647", "B3 ES": "#a32b2c",
          "DQN": "#6a4ce2", "DQN s0": "#6a4ce2", "DQN s1": "#3d2a8f",  # two seeds of one model: one hue, two steps
          "DQN ens": "#ee7fac", "ES": "#f2a600", "v1": "#008a17"}
FALLBACK, INK, MUTED, GRID = "#8a8a8a", "#1f1f1f", "#6b6b6b", "#e6e6e6"
REF = "B2 balance"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": INK, "savefig.dpi": 200})


def color(name):
    return COLORS.get(name, FALLBACK)


def _style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def _read(name):
    p = OUT / name
    if not p.exists():
        print(f"skip: no {p}")
        return None
    return pd.read_csv(p)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def policies(split, out):
    s = _read(f"eval_{split}_summary.csv")
    if s is None:
        return
    s = s[s.fleet == "all"].reset_index(drop=True)
    n = _read(f"eval_{split}_paired.csv") if (OUT / f"eval_{split}_paired.csv").exists()         else _read(f"noise_{split}_summary.csv")  # run-1 file
    n = None if n is None else n[n.reference == REF].set_index("policy")
    panels = [("empty_share", "Empty share (lower is better)"), ("served_share", "Clients served (higher is better)")]
    if n is not None and len(n):
        panels.append(("diff", f"Empty share minus {REF.split()[0]}, 95 % CI"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 0.45 * len(s) + 1.4), sharey=True)
    y = np.arange(len(s))
    for ax, (col, title) in zip(np.atleast_1d(axes), panels):
        _style(ax, "x")
        ax.set_title(title, loc="left", color=INK)
        if col == "diff":
            ax.axvline(0, color=MUTED, lw=1)
            for i, p in enumerate(s.policy):
                if p in n.index:
                    r = n.loc[p]
                    ax.plot([r.ci95_low * 100, r.ci95_high * 100], [i, i], color=color(p), lw=2)
                    ax.plot(r.mean_diff * 100, i, "o", color=color(p), ms=8, mec="white", mew=2)
                    ax.annotate(f"{r.mean_diff * 100:+.1f}", (r.ci95_high * 100, i), xytext=(6, 0),
                                textcoords="offset points", va="center", color=INK, fontsize=9)
            ax.set_xlabel("percentage points", color=INK)
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo, max(hi, 0) + 0.25 * (hi - lo))
            continue
        v = s[col].values
        ax.barh(y, v, color=[color(p) for p in s.policy], height=0.6, edgecolor="white", linewidth=2)
        for i, x in zip(y, v):
            ax.text(x + 0.01, i, f"{x:.1%}", va="center", color=INK, fontsize=9)
        ax.set_xlim(0, 1.15)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(y, s.policy, color=INK)
    ax0.invert_yaxis()
    _save(fig, out / "policies.png")


def by_hour(split, out):
    d = _read(f"eval_{split}_by_hour.csv")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, g in d.groupby("policy", sort=False):
        ax.plot(g.hour, g.empty_share, color=color(name), lw=2, marker="o", ms=4, label=name)
    _style(ax)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("hour of the day")
    ax.set_ylabel("empty share (whole fleet)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(4, d.policy.nunique()))
    _save(fig, out / "empty_by_hour.png")


def _val(d):
    """-> (x, validation empty share) of a log: x = its first column (day, gen), y = val_empty."""
    v = d.dropna(subset=["val_empty"])
    return v.iloc[:, 0], v["val_empty"]


def learning(out):
    seeds = sorted(OUT.glob("train_log_seed*.csv"))
    dqn = [(f"DQN s{p.stem.rsplit('seed', 1)[1]}", pd.read_csv(p)) for p in seeds]
    if not dqn and (OUT / "train_log.csv").exists():
        dqn = [("DQN", pd.read_csv(OUT / "train_log.csv"))]  # run 1
    es = [(n, d) for n, d in (("ES", _read("es_log.csv")), ("B3 ES", _read("es_flow_log.csv")))
          if d is not None and "val_empty" in d]
    panels = [("DQN", dqn)] if dqn else []
    if es:
        panels.append(("Evolution strategies", es))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.6), squeeze=False)
    for ax, (title, logs) in zip(axes[0], panels):
        for name, d in logs:
            tr = next((c for c in ("train_empty", "train_empty_mean") if c in d), None)
            if tr and len(logs) == 1:  # the noisy training curve only when it does not hide another seed
                k = 20 if title == "DQN" else 5
                ax.plot(d.iloc[:, 0], d[tr].rolling(k, min_periods=1).mean(), color=FALLBACK, lw=1.5,
                        label=f"training ({k}-point mean)")
            x, yv = _val(d)
            if not len(yv):
                continue
            i = int(np.argmin(yv.values))
            ax.plot(x, yv, color=color(name), lw=2, marker="o", ms=4,
                    label=f"{name}, validation 2024 (kept: {yv.iloc[i]:.3f})")
            ax.plot(x.iloc[i], yv.iloc[i], "o", ms=10, mfc="none", mec=INK, mew=1.5)
        _style(ax)
        ax.set_xlabel(logs[0][1].columns[0].replace("_", " "))
        ax.set_ylabel("empty share")
        ax.set_title(title, loc="left", color=INK)
        ax.legend(frameon=False, fontsize=8)
    _save(fig, out / "learning.png")


def sensitivity(split, out):
    d = _read(f"sensitivity_{split}_summary.csv")
    if d is None or "vs_ref_mean_diff" not in d:
        return
    d = d.dropna(subset=["vs_ref_mean_diff"])
    d = d[d.policy != REF]
    settings, pols = list(dict.fromkeys(d.setting)), list(dict.fromkeys(d.policy))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(settings) * max(1, len(pols) / 2) + 1.4))
    ax.axvline(0, color=MUTED, lw=1)
    step = 0.7 / max(len(pols), 1)
    for j, p in enumerate(pols):
        g = d[d.policy == p].set_index("setting").reindex(settings)
        y = np.arange(len(settings)) + (j - (len(pols) - 1) / 2) * step
        ax.hlines(y, g.vs_ref_ci95_low * 100, g.vs_ref_ci95_high * 100, color=color(p), lw=2)
        ax.plot(g.vs_ref_mean_diff * 100, y, "o", color=color(p), ms=7, mec="white", mew=1.5, label=p)
    ax.set_yticks(range(len(settings)), settings, color=INK)
    ax.invert_yaxis()
    _style(ax, "x")
    ax.set_xlabel(f"empty share minus {REF.split()[0]} (percentage points, 95 % CI over the days)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(pols))
    _save(fig, out / "sensitivity.png")


def zones(out):
    try:
        z = np.load(DATA / "zones.npz")
        dem = pd.read_parquet(DATA / "demand.parquet", columns=["date", "zone", "n"])
    except (OSError, ImportError) as e:
        print("skip zones:", e)
        return
    per_day = dem.groupby("zone").n.sum() / dem.date.nunique()
    v = np.zeros(len(z["cx"]))
    v[per_day.index.values - 1] = per_day.values  # zones 1-263 in the tables, 0-262 here
    cmap, norm = plt.get_cmap("Blues"), matplotlib.colors.LogNorm(1, max(v.max(), 10))
    fig, ax = plt.subplots(figsize=(6, 6))
    off, xy = z["ring_offsets"], z["ring_xy"]
    for r, zi in enumerate(z["ring_zone"]):
        p = xy[off[r]:off[r + 1]]
        ax.fill(p[:, 0], p[:, 1], color=cmap(norm(max(v[zi], 1))), ec="white", lw=0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.6, label="pickups per day (yellow + green, 2022-2026)")
    _save(fig, out / "zones.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(OUT / "figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policies(a.split, out)
    by_hour(a.split, out)
    learning(out)
    sensitivity(a.split, out)
    zones(out)


if __name__ == "__main__":
    main()
