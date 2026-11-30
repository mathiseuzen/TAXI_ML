"""Direct policy search with Evolution Strategies (ES) on the fleet objective itself.

Why: the DQN rewards each taxi for its own empty time, so a taxi gains by taking a client another taxi would have served
(the fleet gains nothing). Which taxi caused the fleet's saving is hard to tell apart (credit assignment). ES skips the
question: it never looks at one taxi's reward. It scores a whole policy by what the project measures, the empty share of
the fleet over full simulated days (empty on-duty minutes / on-duty minutes, all taxis of both colours pooled), and moves
the policy's parameters in the direction that lowers it. No value function, no per-taxi reward, no gradient through
the simulator: the simulator is a black box that returns one number per policy.

The policy (ESPolicy) is small on purpose: every idle taxi scores its 9 candidates (stay + 8 nearest zones) with a
linear function of the 10 features of taxi.policies.features, plus the B2 pressure (expected clients in 30 minutes per
competing taxi) with a weight that varies with the time of day, a cost of moving that varies with the time of day, the
weekend and the colour, and a drive-time cost that varies with the time of day; 21 numbers in all (layout below). It
takes the best allowed candidate after a small Gumbel noise whose temperature is also learned, as rule B2 does. The
starting point is exactly rule B2 (pressure weight 1, 0.02 per minute of drive, 0.15 to move, temperature 0.05), so ES
starts from the best rule and can only keep it or improve on it on validation.

One generation (OpenAI-ES, Salimans et al. 2017):
  1. draw P/2 random directions e_i; the members are theta + sigma e_i and theta - sigma e_i (antithetic pairs);
  2. run every member on the same D train days with the same seeds (common random numbers: the simulator draws the
     clients with their own generator, so all members meet exactly the same clients and differ only by their decisions);
  3. fitness = - fleet empty share over the D days (+ --served-weight x served share; 0 by default, so the objective
     alone; serving more clients is what lowers the empty share anyway);
  4. replace the fitnesses by their centred ranks (robust to the level of the day and to outliers), estimate the
     gradient as sum_i (rank+_i - rank-_i) e_i / (P sigma) and take an Adam step on theta.
Every --eval-every generations the current theta is run on 8 fixed validation days (taxi.train.spread, the seeds of
taxi.train.evaluate, so the numbers compare with the DQN log); the best one on validation is kept.

--policy flow: the same trainer tunes the planner B3 (taxi.flow.flow) instead. theta = log of its 5 continuous
parameters (horizon, drive_cost, min_gain, lost_weight, prior; hops stays 6), starting exactly at its defaults, so
generation 0 is B3 as hand-tuned on 4 validation days; ES then tunes it on train days against the fleet empty share.
Working in logs keeps every parameter positive and makes one sigma (0.1 = about +-10 %) fit all of them.

Usage (Kaggle CPU, 4 cores), at ~12 s per simulated day per core:
  python -m taxi.es --workers 4                 80 gen. x 16 members x 2 days + 17 x 8 val days = 2,696 days: ~2.3 h
  python -m taxi.es --policy flow --workers 4   30 gen. x 8 members x 4 days + 7 x 8 val days = 1,016 days: ~0.9 h
  (B3 measured here at about 2x the time of B2 per day: ~1.8 h if a B3 day takes 25 s)
  (x1.5 if a Kaggle core is 1.5x slower).
Smoke test: python -m taxi.es [--policy flow] --generations 2 --pop 2 --days-per-gen 1 --val-days 1 --eval-every 1
Writes to TAXI_OUT (prefix es_ or es_flow_): <prefix>best.npz (best theta on validation, generation 0 = the rule as it
is), <prefix>last.npz, <prefix>log.csv. The .npz hold theta and kind ("linear" or "flow"); ESPolicy(path) loads both.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import OUT
from .flow import flow
from .policies import N_CAND, N_PER, features
from .sim import City, FleetSim
from .train import spread

# theta layout
W_LIN = slice(0, 10)  # weights of the 10 per-candidate features (index 6 = drive time / 30, index 9 = log1p pressure)
P0, P_SIN, P_COS = 10, 11, 12  # weight of the raw B2 pressure: P0 + P_SIN sin(t) + P_COS cos(t)
B0, B_SIN, B_COS, B_WEEKEND, B_GREEN = 13, 14, 15, 16, 17  # added to the score of every move (negative = cost)
TT_SIN, TT_COS = 18, 19  # time-of-day change of the drive-time weight
LOG_TEMP = 20
N_THETA = 21


def b2_theta():
    """The parameters that reproduce rule B2 (taxi.policies.balance with its defaults)."""
    th = np.zeros(N_THETA)
    th[6] = -0.02 * 30  # 0.02 per minute of drive, the feature is minutes / 30
    th[P0] = 1.0
    th[B0] = -0.15
    th[LOG_TEMP] = np.log(0.05)
    return th


FLOW_KEYS = ("horizon", "drive_cost", "min_gain", "lost_weight", "prior")  # flow's continuous parameters; hops stays 6


def flow_theta():
    """log of flow's defaults: generation 0 of --policy flow is B3 as it is."""
    return np.log([12.0, 0.01, 0.05, 1.0, 10.0])


class ESPolicy:
    """ESPolicy(path to an .npz with `theta` [and `kind`]) or ESPolicy(theta=array, kind="linear" | "flow").
    kind "linear" (also files without `kind`): the 21-parameter scoring rule above. kind "flow": B3 (taxi.flow.flow)
    with parameters exp(theta) in the order of FLOW_KEYS."""

    def __init__(self, path=None, theta=None, kind="linear"):
        if theta is None:
            d = np.load(path)
            theta, kind = d["theta"], str(d["kind"]) if "kind" in d.files else "linear"
        self.theta, self.kind = np.asarray(theta, dtype=float), kind
        if kind == "flow":
            assert self.theta.shape == (len(FLOW_KEYS),), self.theta.shape
            # rounded to 12 digits so that exp(log(0.01)) is 0.01 again and generation 0 is exactly B3
            self.params = {k: float(f"{v:.12g}") for k, v in zip(FLOW_KEYS, np.exp(self.theta))}
        else:
            assert kind == "linear" and self.theta.shape == (N_THETA,), (kind, self.theta.shape)

    def scores(self, x):
        th, n = self.theta, x.shape[0]
        per = x[:, :N_CAND * N_PER].reshape(n, N_CAND, N_PER).astype(float)
        g = x[:, N_CAND * N_PER:]
        sin, cos, weekend, green = g[:, 0:1], g[:, 1:2], g[:, 7:8] + g[:, 8:9], g[:, 9:10]
        pressure = np.expm1(per[..., 9])  # B2 is linear in the pressure, the feature is its log1p
        s = per @ th[W_LIN] + pressure * (th[P0] + th[P_SIN] * sin + th[P_COS] * cos)
        s += per[..., 6] * (th[TT_SIN] * sin + th[TT_COS] * cos)
        s[:, 1:] += th[B0] + th[B_SIN] * sin + th[B_COS] * cos + th[B_WEEKEND] * weekend + th[B_GREEN] * green
        return s

    def __call__(self, sim, idx):
        if self.kind == "flow":
            # flow caches its plan on the sim by minute; one sim has one policy, so plans of other params never mix
            return flow(sim, idx, **self.params)
        x, _, mask = features(sim, idx)
        u = np.where(mask, self.scores(x), -np.inf)
        return (u + sim.rng.gumbel(size=u.shape) * np.exp(self.theta[LOG_TEMP])).argmax(1)


# ---- parallel evaluation: each worker builds the two cities once
_cities = {}


def _init():
    _cities["train"], _cities["val"] = City("train"), City("val")


def _run(job):
    split, kind, theta, di, seed = job
    r = FleetSim(_cities[split], di, ESPolicy(theta=theta, kind=kind), seed=seed).run()
    return np.array([r.busy.sum(), r.empty.sum(), r.arrived.sum(), r.served.sum()])


def evaluate(ex, split, kind, thetas, days, seeds):
    """-> (empty share, served share) of each theta, pooled over the days (same days and seeds for every theta)."""
    jobs = [(split, kind, th, di, s) for th in thetas for di, s in zip(days, seeds)]
    tot = np.array(list(ex.map(_run, jobs))).reshape(len(thetas), len(days), 4).sum(1)
    busy, empty, arrived, served = tot.T
    return empty / (busy + empty), served / np.maximum(arrived, 1)


def centred_ranks(f):
    r = np.empty(f.size)
    r[np.argsort(f)] = np.arange(f.size)
    return r / (f.size - 1) - 0.5


MODES = {  # per policy: start, file prefix, defaults (generations, pop, days per generation, sigma, lr)
    "linear": (b2_theta, "es", dict(generations=80, pop=16, days_per_gen=2, sigma=0.05, lr=0.02)),
    "flow": (flow_theta, "es_flow", dict(generations=30, pop=8, days_per_gen=4, sigma=0.1, lr=0.05)),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="linear", choices=list(MODES),
                    help="linear: the 21-parameter scoring rule, from B2; flow: log of B3's 5 parameters, from B3")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--pop", type=int, help="members per generation (even: antithetic pairs)")
    ap.add_argument("--days-per-gen", type=int, help="train days every member runs, the same for all")
    ap.add_argument("--sigma", type=float, help="perturbation size (of log-parameters for flow)")
    ap.add_argument("--lr", type=float, help="Adam step size on theta")
    ap.add_argument("--served-weight", type=float, default=0.0, help="fitness = -empty share + this x served share")
    ap.add_argument("--val-days", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    start, prefix, defaults = MODES[a.policy]
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    assert a.pop % 2 == 0 and a.pop >= 2, "--pop must be even"

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n_train = len(City.dates_of("train"))
    val_days = spread(len(City.dates_of("val")), a.val_days, seed=7)
    val_seeds = [1000 + k for k in range(len(val_days))]  # as taxi.train.evaluate
    theta0 = start()
    theta, n = theta0.copy(), theta0.size
    m, v, b1, b2 = np.zeros(n), np.zeros(n), 0.9, 0.999
    log, best = [], np.inf

    def save(name, gen, **extra):
        np.savez(OUT / f"{prefix}_{name}.npz", theta=theta, kind=np.str_(a.policy), generation=gen, **extra)

    def validate(gen, row):
        nonlocal best
        e, s = evaluate(ex, "val", a.policy, [theta], val_days, val_seeds)
        row["val_empty"], row["val_served"] = e[0], s[0]
        if e[0] < best:
            best = e[0]
            save("best", gen, val_empty=e[0])

    def params():
        p = ESPolicy(theta=theta, kind=a.policy)
        return p.params if a.policy == "flow" else {"temp": float(np.exp(theta[LOG_TEMP]))}

    print(f"ES ({a.policy}): {a.generations} generations x {a.pop} members x {a.days_per_gen} days, "
          f"{a.workers} workers; loading cities ...", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        t0 = time.time()
        row = {"gen": 0, **params()}
        validate(0, row)  # generation 0 = the rule as it is (B2 or B3), the reference to beat
        row["seconds"] = time.time() - t0
        log.append(row)
        print(f"gen 0 (start): val_empty={row['val_empty']:.4f} val_served={row['val_served']:.4f} "
              f"seconds={row['seconds']:.0f}", flush=True)

        for gen in range(1, a.generations + 1):
            t0 = time.time()
            eps = rng.standard_normal((a.pop // 2, n))
            members = np.concatenate([theta + a.sigma * eps, theta - a.sigma * eps])
            days = rng.integers(n_train, size=a.days_per_gen)
            seeds = [a.seed * 1_000_000 + gen * 100 + k for k in range(a.days_per_gen)]
            empty, served = evaluate(ex, "train", a.policy, members, days, seeds)
            fit = -empty + a.served_weight * served
            r = centred_ranks(fit)
            grad = (r[: a.pop // 2] - r[a.pop // 2:]) @ eps / (a.pop * a.sigma)
            m, v = b1 * m + (1 - b1) * grad, b2 * v + (1 - b2) * grad ** 2  # Adam, ascent
            theta = theta + a.lr * (m / (1 - b1 ** gen)) / (np.sqrt(v / (1 - b2 ** gen)) + 1e-8)
            save("last", gen)

            row = {"gen": gen, **params(), "days": " ".join(map(str, days)), "train_empty_mean": empty.mean(),
                   "train_empty_best": empty.min(), "train_served_mean": served.mean(),
                   "dist_start": float(np.linalg.norm(theta - theta0))}
            if gen % a.eval_every == 0 or gen == a.generations:
                validate(gen, row)
            row["seconds"] = time.time() - t0
            log.append(row)
            pd.DataFrame(log).to_csv(OUT / f"{prefix}_log.csv", index=False)
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    print(f"best validation empty share {best:.4f} -> {OUT / f'{prefix}_best.npz'}", flush=True)


if __name__ == "__main__":
    main()
