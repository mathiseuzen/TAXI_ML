"""Fleet simulator: many taxis share the demand of each zone. Rules and assumptions: docs/methodology/09-fleet.md.

Time moves in steps of 5 minutes. At each step, the clients of each zone arrive (Poisson, mean = scale x pickups per
hour x step) and are given at random to the idle taxis of that zone: a zone with more idle taxis than clients leaves
some of them waiting. Idle taxis decide when they finish a trip and at each new hour; a decision is stay, or drive empty
to another zone (same time and cost as in simulator.py).

The policy is learned by iteration (a mean-field equilibrium): train a Q table for one taxi in a city where the client
rate of a zone is divided by the mean number of idle taxis there, simulate the whole fleet with that policy to measure
the new mean numbers, and repeat with damping until the numbers stop moving.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import policy as pol
from policy import LR_MIN
import simulator as sim

REPORT = Path(__file__).resolve().parent.parent / "data" / "raw" / "tlc_monthly_report.csv"  # see 13-fleet-size.md
DT = 1 / 12  # hours per step
WARMUP_H = 12  # hours simulated before the measured week, so the fleet is not at its start positions
TEMP = 3.0  # USD: the fleet policy picks an action with probability ~ exp(Q / TEMP); see 09-fleet.md
DAMPING = 0.5  # share of the newly measured idle-taxi numbers used in each iteration


def simulate_fleet(env, policy, scale, n_taxis=1000, days=7, seed=0):
    """Run the fleet for `days` days (after a warm-up). `n_taxis` is a number, or an array [weekday, hour] of taxis on
    duty (see fleet_profile). Returns rates per taxi-hour on duty by hour of day, and the mean number of idle taxis per
    (weekday, hour, zone)."""
    rng = np.random.default_rng(seed)
    profile = np.broadcast_to(np.asarray(n_taxis, dtype=float), (7, 24))
    n, nz = int(np.ceil(profile.max())), env.nz  # n = pool of taxis; the ones on duty are those with a finite free_at
    t0 = -WARMUP_H
    zone = np.zeros(n, dtype=int)
    on = np.zeros(n, dtype=bool)
    free_at = np.full(n, np.inf)  # time at which the taxi is idle again (after an empty drive or a trip); off duty: never
    next_dec = np.full(n, np.inf)  # time of its next decision
    duty_hours = np.zeros(24)  # taxi-hours on duty, by hour of day
    rev, cost, trips = np.zeros(24), np.zeros(24), np.zeros(24)
    busy, edrive = np.zeros(24), np.zeros(24)  # hours carrying a client / driving empty to another zone
    occ, occ_steps = np.zeros((7, 24, nz)), np.zeros((7, 24))
    live_policy = getattr(policy, "live", False)  # a policy that sees the idle taxis around it (see Live)
    if live_policy:
        policy.reset(n)

    for k in range(int(round((days * 24 + WARMUP_H) / DT))):
        t = t0 + k * DT
        w, h = int((t // 24) % 7), int(t % 24)
        live = t >= 0  # measure after the warm-up only

        want, n_on = int(round(profile[w, h])), int(on.sum())  # taxis go on or off duty with the profile
        if n_on > want:  # only idle taxis leave
            idle_on = np.flatnonzero(on & (free_at <= t + 1e-9))
            off = rng.choice(idle_on, min(n_on - want, idle_on.size), replace=False)
            on[off], free_at[off], next_dec[off] = False, np.inf, np.inf
        elif n_on < want:  # new taxis start where the pickups are
            new = np.flatnonzero(~on)[: want - n_on]
            share = env.R[w, h].cumsum()
            zone[new] = np.minimum(np.searchsorted(share, rng.random(new.size) * share[-1]), nz - 1)
            on[new], free_at[new], next_dec[new] = True, t, t
            if live_policy:
                policy.activate(new)
        if live:
            duty_hours[h] += on.sum() * DT

        d = np.flatnonzero((free_at <= t + 1e-9) & (next_dec <= t + 1e-9))  # idle taxis that decide now
        if d.size:
            z = zone[d]
            if live_policy:
                x = policy(env, d, z, w, h, t, np.bincount(zone[free_at <= t + 1e-9], minlength=nz))
            else:
                x = policy(env, z, np.full(d.size, w), np.full(d.size, h))
            move = x != z
            if move.any():
                m, zm, xm = d[move], z[move], x[move]
                if live:
                    cost[h] += (env.DIST[zm, xm] * env.cost_per_km).sum()
                    edrive[h] += env.DUR[h, zm, xm].sum()
                free_at[m] = t + env.DUR[h, zm, xm]
                zone[m] = xm
            next_dec[d] = np.floor(np.maximum(free_at[d], t)) + 1  # the next hour

        ii = np.flatnonzero(free_at <= t + 1e-9)  # idle taxis, waiting for a client
        if live:
            occ[w, h] += np.bincount(zone[ii], minlength=nz)
            occ_steps[w, h] += 1
        arrivals = rng.poisson(scale * env.R[w, h] * DT)
        if ii.size:
            zi = zone[ii]
            order = np.lexsort((rng.random(ii.size), zi))  # random order inside each zone
            ii, zi = ii[order], zi[order]
            rank = np.arange(ii.size) - np.searchsorted(zi, zi)
            s = ii[rank < arrivals[zi]]  # the first `arrivals` taxis of each zone get a client
            if s.size:
                zs = zone[s]
                dest = np.minimum((env.P_cdf[w, h, zs] < rng.random(s.size)[:, None]).sum(axis=1), nz - 1)
                if live_policy:
                    policy.credit(s, env.F[w, h, zs], env.DUR[h, zs, dest])
                if live:
                    rev[h] += env.F[w, h, zs].sum()
                    trips[h] += s.size
                    busy[h] += env.DUR[h, zs, dest].sum()
                zone[s] = dest
                free_at[s] = t + env.DUR[h, zs, dest]
                next_dec[s] = free_at[s]  # decide again when the trip ends

    taxi_hours = np.maximum(duty_hours, 1e-9)  # taxi-hours on duty observed in each hour of the day
    return {
        "net_per_hour": (rev - cost) / taxi_hours,
        "trips_per_hour": trips / taxi_hours,
        "trips_total": trips,  # trips served over the measured days, by hour of day
        "cost_per_hour": cost / taxi_hours,
        "revenue_per_hour": rev / taxi_hours,
        "busy_share": busy / taxi_hours,  # share of the time with a client; 1 - busy_share is the empty time
        "drive_share": edrive / taxi_hours,  # share of the time driving empty (the rest of the empty time is waiting)
        "occupancy": occ / np.maximum(occ_steps, 1)[..., None],
    }


def run(env, policy, scale, n_seeds=5, n_taxis=1000, seed0=0):
    """Mean of several fleet runs; `net_sd` is the standard deviation of the daily mean income between runs."""
    runs = [simulate_fleet(env, policy, scale, n_taxis, seed=seed0 + s) for s in range(n_seeds)]
    out = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    out["net_sd"] = float(np.std([r["net_per_hour"].mean() for r in runs]))
    return out


def calibrate_scale(env, target=sim.TRIPS_PER_HOUR_TARGET, n_taxis=1000, iters=14, seed=0):
    """Demand scale so that a fleet that never moves makes `target` trips per taxi-hour (bisection). It plays the role
    that alpha plays for one taxi: how many taxis there are for the demand."""
    lo, hi = 1e-3, 100.0
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        rate = simulate_fleet(env, sim.stay, mid, n_taxis, seed=seed)["trips_per_hour"].mean()
        lo, hi = (mid, hi) if rate < target else (lo, mid)
    return float(np.sqrt(lo * hi))


def occupied(env):
    """Taxis carrying a client at the same time, by (weekday, hour): clients per hour x mean trip time."""
    pmf = np.diff(env.P_cdf, axis=3, prepend=0)
    return (env.R * np.einsum("whzk,hzk->whz", pmf, env.DUR)).sum(axis=2)


def peak_occupied(env):
    """Most taxis carrying a client at the same time, in the busiest (weekday, hour). No fleet smaller than this can
    serve the observed demand."""
    return float(occupied(env).max())


def fleet_profile(env):
    """Yellow taxis on duty by (weekday, hour) for the years of `env`, see 13-fleet-size.md. Average over the week =
    taxis on the road at one time in the TLC monthly report (vehicles per day x hours per day / 24, mean of the months
    of those years). Shape over the week = taxis carrying a client (an assumption: the report has no hourly figures)."""
    r = pd.read_csv(REPORT, thousands=",")
    r = r[(r["License Class"] == "Yellow") & r["Month/Year"].str[:4].astype(int).isin(env.years)]
    on_road = (pd.to_numeric(r["Vehicles Per Day"]) * pd.to_numeric(r["Avg Hours Per Day Per Vehicle"]) / 24).mean()
    occ = occupied(env)
    return occ / occ.mean() * on_road


CROWD_EDGES = (0.15, 0.5, 1.5)  # crowd bins: other idle taxis in the zone / clients per hour of the zone; see 11-live-fleet.md


class Live:
    """Policy shared by all taxis that sees how crowded its zone is, and that can learn while the fleet runs.

    State: (weekday, hour, zone, crowd bin). Actions as in policy.py. Each taxi's last decision is updated when it
    decides again, with the fares earned and the empty-drive cost in between (Q-learning, one table for all taxis).
    """

    live = True

    def __init__(self, env, gamma_h, learn=True, eps=0.0, Q=None, seed=0, objective="income", record=False):
        shape = (7, 24, env.nz, len(CROWD_EDGES) + 1, 1 + env.k)
        self.Q = np.zeros(shape, dtype=np.float32) if Q is None else Q
        self.visits = np.zeros(self.Q.size, dtype=np.float32)
        self.gamma, self.learn, self.eps, self.rng = gamma_h, learn, eps, np.random.default_rng(seed)
        self.busy_obj = objective == "busy_time"  # reward = hours with a client (empty time = the rest); else income
        self.record = record  # count decisions by state (stay or move) and moves by (from, to) zone
        self.stat = np.zeros(shape[:4] + (2,))
        self.flows = np.zeros((env.nz, env.nz))

    def reset(self, n):
        self.prev, self.acc, self.t_prev = np.full(n, -1), np.zeros(n), np.zeros(n)

    def activate(self, taxis):  # a taxi that comes on duty has no earlier decision to update
        self.prev[taxis], self.acc[taxis] = -1, 0.0

    def credit(self, taxis, fares, hours):
        self.acc[taxis] += hours if self.busy_obj else fares

    def __call__(self, env, d, z, w, h, t, idle):
        nz, n_act = env.nz, self.Q.shape[-1]
        c = np.searchsorted(CROWD_EDGES, (idle[z] - 1) / np.maximum(env.R[w, h, z], 0.1))
        s = ((w * 24 + h) * nz + z) * (len(CROWD_EDGES) + 1) + c
        q = self.Q.reshape(-1, n_act)[s]
        if self.learn:
            ok = self.prev[d] >= 0
            target = self.acc[d][ok] + self.gamma ** (t - self.t_prev[d][ok]) * q[ok].max(axis=1)
            u, inv = np.unique(self.prev[d][ok], return_inverse=True)
            n_u = np.bincount(inv)
            self.visits[u] += n_u
            Qf = self.Q.reshape(-1)
            Qf[u] += np.maximum(LR_MIN, self.visits[u] ** -0.6) * (np.bincount(inv, target) / n_u - Qf[u])
        a = q.argmax(axis=1)
        a = np.where(self.rng.random(d.size) < self.eps, self.rng.integers(0, n_act, d.size), a)
        x = pol.targets(env, z)[np.arange(d.size), a]
        if self.record:
            np.add.at(self.stat, (w, h, z, c, (a > 0).astype(int)), 1)
            np.add.at(self.flows, (z, x), 1)
        if self.learn:
            self.prev[d], self.t_prev[d] = s * n_act + a, t
            self.acc[d] = 0.0 if self.busy_obj else -np.where(x != z, env.DIST[z, x] * env.cost_per_km, 0.0)
        return x


class LocalGreedy:
    """No learning: go to the near zone (or stay) with the most expected fare per idle taxi, minus the drive cost."""

    live = True

    def reset(self, n):
        pass

    def activate(self, taxis):
        pass

    def credit(self, taxis, fares, hours):
        pass

    def __call__(self, env, d, z, w, h, t, idle):
        tg = pol.targets(env, z)
        rate = env.R[w, h][tg] * env.F[w, h][tg] / (idle[tg] + (tg != z[:, None]))  # a taxi arriving adds itself
        score = rate - np.where(tg != z[:, None], env.DIST[z[:, None], tg] * env.cost_per_km, 0.0)
        return tg[np.arange(d.size), score.argmax(axis=1)]


def served_share(env, r, n_taxis=None):
    """Share of the observed pickups that the fleet served over the measured week (`n_taxis` is not needed any more)."""
    return float(r["trips_total"].sum() / env.R.sum())


def train_live(env, gamma_h, n_taxis, episodes=20, eps=(0.3, 0.05), objective="income", log=print):
    """Let the fleet learn by running: each episode is a warm-up plus one week with the same shared table."""
    L, history = Live(env, gamma_h, objective=objective), []
    for ep in range(episodes):
        L.eps = eps[0] + (eps[1] - eps[0]) * ep / max(episodes - 1, 1)
        r = simulate_fleet(env, L, 1.0, n_taxis, seed=ep)
        history.append({"episode": ep + 1, "eps": L.eps, "net_per_hour": float(r["net_per_hour"].mean()),
                        "trips_per_hour": float(r["trips_per_hour"].mean()),
                        "empty_share": 1 - float(r["busy_share"].mean()), "served_share": served_share(env, r, n_taxis)})
        log(f"episode {ep + 1}: empty {history[-1]['empty_share']:.3f}, served {history[-1]['served_share']:.3f}")
    return L, history


def softmax_policy(Q, temp=TEMP, seed=0):
    """Pick each action with probability ~ exp(Q / temp). Taxis in the same state then split between close options
    instead of all going to the same zone. A state never seen in training (all Q at 0) stays."""
    rng = np.random.default_rng(seed)

    def policy(env, z, w, h):
        q = Q[w, h, z]
        p = np.exp((q - q.max(axis=1, keepdims=True)) / temp)
        p /= p.sum(axis=1, keepdims=True)
        a = np.minimum((p.cumsum(axis=1) < rng.random(z.size)[:, None]).sum(axis=1), q.shape[1] - 1)
        a = np.where((q != 0).any(axis=1), a, 0)
        return pol.targets(env, z)[np.arange(z.size), a]

    return policy


def train_equilibrium(env, scale, gamma_h, iters=8, n_seeds=4, n_taxis=1000, steps=(6000, 2000), log=print):
    """Iterate between learning one taxi's Q in the city shaped by the others and simulating the fleet."""
    m = run(env, sim.stay, scale, n_seeds, n_taxis)["occupancy"]  # mean idle taxis if nobody moves
    Q, history = None, []
    for it in range(iters):
        field = scale / (1 + m)  # a client in zone x goes to one of the (1 + m) taxis waiting there
        if Q is None:
            Q, _ = pol.train_q(env, field, gamma_h=gamma_h, steps=steps[0])
        else:
            Q, _ = pol.train_q(env, field, gamma_h=gamma_h, steps=steps[1], Q0=Q, visits0=10, eps=(0.1, 0.05),
                               seed=1234 + it)
        res = run(env, softmax_policy(Q, seed=it), scale, n_seeds, n_taxis, seed0=1000 * (it + 1))
        change = float(np.abs(res["occupancy"] - m).mean())
        history.append({"iteration": it + 1, "net_per_hour": float(res["net_per_hour"].mean()),
                        "trips_per_hour": float(res["trips_per_hour"].mean()), "occupancy_change": change})
        log(f"iteration {it + 1}: net {history[-1]['net_per_hour']:.2f} USD/h, "
            f"trips {history[-1]['trips_per_hour']:.2f}/h, change in idle taxis per zone {change:.4f}")
        m = (1 - DAMPING) * m + DAMPING * res["occupancy"]
    return Q, history
