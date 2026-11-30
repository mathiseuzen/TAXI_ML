"""Compare policies on days of a split never used for training: the rules and any number of learned models.

Usage: python -m taxi.evaluate --split test --days 28 [--models DQN=outputs/dqn_best.npz "DQN ens=a.npz+b.npz" ES=es.npz]
       [--ref "B2 balance"] [--workers 4]
A model file holding several networks joined by '+' is an ensemble (Q-values averaged); a file with `theta` is an ES policy.
Every policy runs on the same days with the same seeds, hence the same clients (sim.FleetSim keeps a separate random
generator for the demand), so differences come from the decisions. A day is the unit of the paired comparison.
Writes to TAXI_OUT: eval_<split>_summary.csv (policy x colour), eval_<split>_by_hour.csv, eval_<split>_by_day.csv and
eval_<split>_paired.csv (each policy - reference, per day: mean, 95 % bootstrap interval over the days, sign test).
The noise of one simulated day (same day, two seeds) was measured once: sd 0.0012 of the DQN - B2 difference (run 1).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np
import pandas as pd

from .config import OUT
from .sim import City, FleetSim

_city = None


def spread(n_dates, k, seed):
    """k day indices spread over the period (one per block, random inside the block)."""
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, n_dates, k + 1).astype(int)
    return [int(rng.integers(a, max(a + 1, b))) for a, b in zip(edges[:-1], edges[1:])]


def rules():
    from .flow import flow
    from .policies import BASELINES
    return {**BASELINES, "B3 flow": flow}


def load_policy(name, path=None):
    """A rule by name, or a learned model from its file(s)."""
    if not path:
        return rules()[name]
    if "theta" in np.load(str(path).split("+")[0]).files:
        from .es import ESPolicy
        return ESPolicy(path)
    from .model import NumpyPolicy
    return NumpyPolicy(path)


def _init(split, consts=None):
    global _city
    from . import sim
    for k, v in (consts or {}).items():
        assert hasattr(sim, k), k
        setattr(sim, k, v)  # before City(): SHAPE_MIX is read there
    _city = City(split)


def _run(job):
    name, path, di, seed, fleet_scale, demand_scale = job
    r = FleetSim(_city, di, load_policy(name, path), seed=seed, fleet_scale=fleet_scale, demand_scale=demand_scale).run()
    return name, di, r


def paired(by_day, ref, col="empty_share", seed=0):
    """Each policy - ref, day by day: mean, 95 % bootstrap interval over the days, days better, two-sided sign test."""
    w = by_day.pivot(index="day_index", columns="policy", values=col)
    rng, out = np.random.default_rng(seed), []
    for pol in w.columns:
        if pol == ref:
            continue
        diff = (w[pol] - w[ref]).dropna().values
        n, k = len(diff), int((diff < 0).sum())
        lo, hi = np.percentile(rng.choice(diff, (10_000, n)).mean(1), [2.5, 97.5])
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
        out.append({"policy": pol, "reference": ref, "mean_diff": diff.mean(), "ci95_low": lo, "ci95_high": hi,
                    "day_sd": diff.std(ddof=1), "days_better": k, "days": n, "sign_test_p": p})
    return pd.DataFrame(out)


def run_days(split, policies, days, workers, consts=None, fleet_scale=1.0, demand_scale=1.0, seed0=5000):
    """policies: {name: path or None}. -> list of (name, day index, Result), same seeds for every policy."""
    jobs = [(n, p, di, seed0 + k, fleet_scale, demand_scale) for k, di in enumerate(days) for n, p in policies.items()]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(split, consts)) as ex:
        out = []
        for name, di, r in ex.map(_run, jobs):
            s = r.summary()
            print(f"{name:12s} day {di:4d}: empty {s['empty_share']:.4f} served {s['served_share']:.4f}", flush=True)
            out.append((name, di, r))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--models", nargs="*", default=[f"DQN={OUT / 'dqn_best.npz'}"], metavar="NAME=PATH")
    ap.add_argument("--rules", nargs="*", default=None, help="rules to run (default: all)")
    ap.add_argument("--ref", default="B2 balance", help="reference of the paired comparison")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args(argv)

    models = dict(x.split("=", 1) for x in a.models)
    missing = [n for n, p in models.items() if not all(os.path.exists(q) for q in p.split("+"))]
    for n in missing:
        print(f"skipped {n}: no file {models.pop(n)}")
    policies = {**{n: None for n in (a.rules if a.rules is not None else rules())}, **models}
    days = spread(len(City.dates_of(a.split)), a.days, seed=11)
    results = run_days(a.split, policies, days, a.workers)

    sums, by_day, by_hour, rows = {}, [], [], []
    for name, di, r in results:
        acc = sums.setdefault(name, {k: 0 for k in ("busy", "empty", "drive", "arrived", "served", "wait", "moves")})
        for k in acc:
            acc[k] = acc[k] + getattr(r, k)
        by_day.append({"policy": name, "day_index": di, **r.summary()})
    for name, s in sums.items():
        for ct, label in ((0, "yellow"), (1, "green"), (slice(None), "all")):
            b, e = s["busy"][ct].sum(), s["empty"][ct].sum()
            rows.append({"split": a.split, "policy": name, "fleet": label, "days": len(days),
                         "empty_share": e / (b + e), "drive_share": s["drive"][ct].sum() / (b + e),
                         "served_share": s["served"][ct].sum() / s["arrived"][ct].sum(),
                         "wait_min": s["wait"][ct].sum() / max(s["served"][ct].sum(), 1),
                         "moves_per_taxi_hour": s["moves"][ct].sum() / (b + e) * 60})
        for h in range(24):
            b, e = s["busy"][:, h].sum(), s["empty"][:, h].sum()
            by_hour.append({"policy": name, "hour": h, "empty_share": e / max(b + e, 1),
                            "served_share": s["served"][:, h].sum() / max(s["arrived"][:, h].sum(), 1)})
    OUT.mkdir(parents=True, exist_ok=True)
    summary, by_day = pd.DataFrame(rows), pd.DataFrame(by_day)
    summary.to_csv(OUT / f"eval_{a.split}_summary.csv", index=False)
    pd.DataFrame(by_hour).to_csv(OUT / f"eval_{a.split}_by_hour.csv", index=False)
    by_day.to_csv(OUT / f"eval_{a.split}_by_day.csv", index=False)
    pr = paired(by_day, a.ref) if a.ref in policies else pd.DataFrame()
    pr.to_csv(OUT / f"eval_{a.split}_paired.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(summary[summary.fleet == "all"].sort_values("empty_share").to_string(index=False))
        print(f"\npaired differences in empty share vs {a.ref} (negative = better):")
        print(pr.to_string(index=False))


def _self_check():
    d = pd.DataFrame({"policy": ["A"] * 4 + ["B"] * 4, "day_index": list(range(4)) * 2,
                      "empty_share": [0.5, 0.6, 0.55, 0.52, 0.49, 0.58, 0.54, 0.50]})
    r = paired(d, "A")
    assert r.days_better.item() == 4 and abs(r.mean_diff.item() + 0.015) < 1e-9 and r.ci95_high.item() < 0
    print("paired ok")


if __name__ == "__main__":
    main()
