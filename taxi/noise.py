"""How much of a difference between two policies is noise? Day-by-day paired comparison on the evaluation days.

Usage: python -m taxi.noise --split test --days 28 [--model outputs/dqn_best.npz] [--workers 8]
Runs every policy on the same days as taxi.evaluate (same days, same seeds: set A reproduces its table), then on a
second set of seeds (set B). A day is the unit: the empty share of a policy on a day is its fleet empty time / on-duty time.
Writes to TAXI_OUT: noise_<split>_by_day.csv and noise_<split>_summary.csv.

Reading: `diff` = policy - reference per day (negative = the policy has less empty time). The 95 % interval is
bootstrap over the days (10,000 resamples): it covers the choice of days, not a change of year. `seed_sd` is the sd of the day-level
difference between two seeds of the same day, divided by sqrt(2): the noise of one simulated day.
"""
import argparse
import os
from math import comb
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import OUT
from .evaluate import _init, _run
from .policies import BASELINES
from .sim import City
from .train import spread


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--model", default=str(OUT / "dqn_best.npz"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args(argv)

    names = list(BASELINES) + ["DQN"]
    days = spread(len(City.dates_of(a.split)), a.days, seed=11)  # the days of taxi.evaluate
    jobs = [(n, a.model, di, base + k) for base in (5000, 9000) for k, di in enumerate(days) for n in names]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.split,)) as ex:
        for job, (name, di, r) in zip(jobs, ex.map(_run, jobs)):
            s = r.summary()
            rows.append({"policy": name, "day_index": di, "seed_set": "A" if job[3] < 9000 else "B",
                         "empty_share": s["empty_share"], "served_share": s["served_share"]})
            print(len(rows), "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"noise_{a.split}_by_day.csv", index=False)

    w = d.pivot_table(index=["day_index", "seed_set"], columns="policy", values="empty_share")
    wd = d.pivot_table(index=["day_index", "seed_set"], columns="policy", values="served_share")
    day = w.groupby("day_index").mean()  # a day's value = mean over the two seeds
    rng = np.random.default_rng(0)
    out = []
    for pol, ref in [("DQN", "B2 balance"), ("DQN", "B1 hotspot"), ("DQN", "B0 stay"), ("B2 balance", "B1 hotspot"),
                     ("B2 balance", "B0 stay")]:
        if True:
            diff = day[pol] - day[ref]
            sd = diff.std(ddof=1)
            ab = (w[pol] - w[ref]).unstack("seed_set")  # the same day under the two seed sets
            seed_sd = (ab["A"] - ab["B"]).std(ddof=1) / np.sqrt(2)
            m, n, k = diff.mean(), len(diff), int((diff < 0).sum())
            boot = rng.choice(diff.values, (10_000, n)).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)  # two-sided sign test
            out.append({"policy": pol, "reference": ref, "mean_diff": m, "ci95_low": lo, "ci95_high": hi,
                        "day_sd": sd, "seed_sd": seed_sd, "days_better": k, "days": n, "sign_test_p": p})
    res = pd.DataFrame(out)
    res.to_csv(OUT / f"noise_{a.split}_summary.csv", index=False)
    print("\nempty share by policy, set A (reproduces taxi.evaluate), mean of the days:")
    print(w.xs("A", level="seed_set").mean().round(4).to_string())
    print("\nserved share, set A:")
    print(wd.xs("A", level="seed_set").mean().round(4).to_string())
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\npaired differences in empty share (negative = policy better):")
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
