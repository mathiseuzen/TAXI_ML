"""Compare the learned policy with the three rules on days of a split never used for training or model choice.

Usage: python -m taxi.evaluate --split test --days 28 [--model outputs/dqn_best.npz] [--workers 4]
Writes to TAXI_OUT: eval_<split>_summary.csv (one row per policy and colour), eval_<split>_by_hour.csv.
Every policy runs on the same days with the same seeds, hence exactly the same clients (sim.FleetSim keeps a separate
random generator for the demand), so differences come from the decisions.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import OUT
from .model import NumpyPolicy
from .policies import BASELINES
from .sim import City, FleetSim
from .train import spread

_city = None


def _init(split):
    global _city
    _city = City(split)


def _run(job):
    name, model, di, seed = job
    pol = NumpyPolicy(model) if name == "DQN" else BASELINES[name]
    r = FleetSim(_city, di, pol, seed=seed).run()
    return name, di, r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--model", default=str(OUT / "dqn_best.npz"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args(argv)

    names = list(BASELINES) + (["DQN"] if os.path.exists(a.model) else [])
    if "DQN" not in names:
        print(f"no model at {a.model}: baselines only")
    n_dates = len(City.dates_of(a.split))
    days = spread(n_dates, a.days, seed=11)
    jobs = [(n, a.model, di, 5000 + k) for k, di in enumerate(days) for n in names]
    sums, by_hour = {}, []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.split,)) as ex:
        for name, di, r in ex.map(_run, jobs):
            acc = sums.setdefault(name, {k: 0 for k in ("busy", "empty", "drive", "arrived", "served", "wait", "moves")})
            for k in acc:
                acc[k] = acc[k] + getattr(r, k)
            print(f"{name:11s} day {di:4d}: empty {r.summary()['empty_share']:.3f} served {r.summary()['served_share']:.3f}",
                  flush=True)

    rows = []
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
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / f"eval_{a.split}_summary.csv", index=False)
    pd.DataFrame(by_hour).to_csv(OUT / f"eval_{a.split}_by_hour.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(summary[summary.fleet != "green"].to_string(index=False))


if __name__ == "__main__":
    main()
