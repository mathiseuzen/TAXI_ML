"""Fleet simulator: many taxis share the demand of each zone. Rules and assumptions: docs/methodology/09-fleet.md.

Time moves in steps of 5 minutes. At each step, the clients of each zone arrive (Poisson, mean = scale x pickups per
hour x step) and are given at random to the idle taxis of that zone: a zone with more idle taxis than clients leaves
some of them waiting. Idle taxis decide when they finish a trip and at each new hour; a decision is stay, or drive empty
to another zone (same time and cost as in simulator.py).

The policy is learned by iteration (a mean-field equilibrium): train a Q table for one taxi in a city where the client
rate of a zone is divided by the mean number of idle taxis there, simulate the whole fleet with that policy to measure
the new mean numbers, and repeat with damping until the numbers stop moving.
"""
import numpy as np

import policy as pol
import simulator as sim

DT = 1 / 12  # hours per step
WARMUP_H = 12  # hours simulated before the measured week, so the fleet is not at its start positions
TEMP = 3.0  # USD: the fleet policy picks an action with probability ~ exp(Q / TEMP); see 09-fleet.md
DAMPING = 0.5  # share of the newly measured idle-taxi numbers used in each iteration


def simulate_fleet(env, policy, scale, n_taxis=1000, days=7, seed=0):
    """Run n_taxis taxis for `days` days (after a warm-up). Returns rates per taxi-hour by hour of day, and the mean
    number of idle taxis per (weekday, hour, zone)."""
    rng = np.random.default_rng(seed)
    n, nz = n_taxis, env.nz
    t0 = -WARMUP_H
    share = env.R[int((t0 // 24) % 7), int(t0 % 24)].cumsum()  # start positions follow the pickup share
    zone = np.minimum(np.searchsorted(share, rng.random(n) * share[-1]), nz - 1)
    free_at = np.full(n, float(t0))  # time at which the taxi is idle again (after an empty drive or a trip)
    next_dec = np.full(n, float(t0))  # time of its next decision
    rev, cost, trips = np.zeros(24), np.zeros(24), np.zeros(24)
    occ, occ_steps = np.zeros((7, 24, nz)), np.zeros((7, 24))

    for k in range(int(round((days * 24 + WARMUP_H) / DT))):
        t = t0 + k * DT
        w, h = int((t // 24) % 7), int(t % 24)
        live = t >= 0  # measure after the warm-up only

        d = np.flatnonzero((free_at <= t + 1e-9) & (next_dec <= t + 1e-9))  # idle taxis that decide now
        if d.size:
            z = zone[d]
            x = policy(env, z, np.full(d.size, w), np.full(d.size, h))
            move = x != z
            if move.any():
                m, zm, xm = d[move], z[move], x[move]
                if live:
                    cost[h] += (env.DIST[zm, xm] * env.cost_per_km).sum()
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
                if live:
                    rev[h] += env.F[w, h, zs].sum()
                    trips[h] += s.size
                zone[s] = dest
                free_at[s] = t + env.DUR[h, zs, dest]
                next_dec[s] = free_at[s]  # decide again when the trip ends

    taxi_hours = n * days  # taxi-hours observed in each hour of the day
    return {
        "net_per_hour": (rev - cost) / taxi_hours,
        "trips_per_hour": trips / taxi_hours,
        "cost_per_hour": cost / taxi_hours,
        "revenue_per_hour": rev / taxi_hours,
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
