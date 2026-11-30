"""Does the ranking of the policies survive other simulator assumptions? Nothing is retrained: the policies run as they
are in simulators with another fleet size, demand level, fleet shape, client patience or matching radius. Same days and
seeds for every policy and every setting.

Usage: python -m taxi.sensitivity --split test --days 12 --rules "B0 stay" "B2 balance" --models DQN=a.npz [--workers 4]
Writes to TAXI_OUT: sensitivity_<split>.csv (setting x day x policy) and sensitivity_<split>_summary.csv (mean empty
share per policy and setting, and each policy - ref with its 95 % interval over the days).
"""
import argparse
import os

import pandas as pd

from .config import OUT
from .evaluate import paired, run_days, spread
from .sim import City

# (label, constants of taxi/sim.py to override, fleet scale, demand scale); the base values are in sim.py
SETTINGS = [
    ("base", {}, 1.0, 1.0),
    ("fleet x0.8", {}, 0.8, 1.0),
    ("fleet x1.2", {}, 1.2, 1.0),
    ("demand x0.8", {}, 1.0, 0.8),
    ("demand x1.2", {}, 1.0, 1.2),
    ("SHAPE_MIX 0 (flat fleet)", {"SHAPE_MIX": 0.0}, 1.0, 1.0),
    ("SHAPE_MIX 1 (fleet = occupied taxis)", {"SHAPE_MIX": 1.0}, 1.0, 1.0),
    ("PATIENCE 5 min", {"PATIENCE": 5}, 1.0, 1.0),
    ("PATIENCE 20 min", {"PATIENCE": 20}, 1.0, 1.0),
    ("MATCH_RADIUS 5 min", {"MATCH_RADIUS": 5.0}, 1.0, 1.0),
    ("MATCH_RADIUS 15 min", {"MATCH_RADIUS": 15.0}, 1.0, 1.0),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--rules", nargs="*", default=["B0 stay", "B2 balance"])
    ap.add_argument("--models", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--ref", default="B2 balance")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args(argv)

    policies = {**{n: None for n in a.rules}, **dict(x.split("=", 1) for x in a.models)}
    days = spread(len(City.dates_of(a.split)), a.days, seed=11)
    rows = []
    for label, consts, fs, ds in SETTINGS:
        for name, di, r in run_days(a.split, policies, days, a.workers, consts, fs, ds):
            rows.append({"setting": label, "policy": name, "day_index": di, **r.summary()})
        print(f"done: {label}", flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"sensitivity_{a.split}.csv", index=False)

    out = []
    for label, *_ in SETTINGS:
        g = d[d.setting == label]
        means = g.groupby("policy")[["empty_share", "served_share"]].mean()
        pr = paired(g, a.ref).set_index("policy") if a.ref in policies else pd.DataFrame()
        for pol, m in means.iterrows():
            row = {"setting": label, "policy": pol, "empty_share": m.empty_share, "served_share": m.served_share}
            if pol in pr.index:
                row.update({f"vs_ref_{k}": pr.loc[pol, k] for k in ("mean_diff", "ci95_low", "ci95_high", "days_better")})
            out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(OUT / f"sensitivity_{a.split}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
