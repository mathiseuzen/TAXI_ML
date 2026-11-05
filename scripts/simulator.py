"""Zone-level taxi simulator. Rules and assumptions: docs/methodology/05-simulator.md.

A taxi is idle in a zone. A policy picks a target zone (the same zone means stay). The taxi drives there empty
(time and cost from the zone-pair tables), waits for a client (exponential, rate = alpha x pickups per hour of the
zone), drives the trip (destination drawn from the observed flows, mean duration of the pair) and earns the average
fare of the zone. Everything is vectorised over many taxis.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEMAND = ROOT / "data" / "processed" / "yellow_demand_hourly.parquet"
TRANSITIONS = ROOT / "data" / "processed" / "yellow_transitions.parquet"
PAIRS = ROOT / "data" / "processed" / "zone_pair_distance.parquet"

COST_PER_KM = 8 / 100  # team assumption: 8 USD per 100 km of empty travel
KM_PER_MILE = 1.609344  # TLC trip_distance is in miles
N_NEIGHBORS = 8  # team decision: actions are stay or one of the 8 nearest zones
TRIPS_PER_HOUR_TARGET = 2.0  # team decision: a taxi that stays put makes 2 trips per hour on average


class Env:
    """Parameters of the simulated city for one split ('train' = 2022-2024, 'test' = 2025-2026)."""

    def __init__(self, split: str):
        d = pd.read_parquet(
            DEMAND, columns=["pickup_date", "hour", "weekday", "pu_zone", "trips", "fare_sum", "fare_n", "split"]
        )
        d = d[d["split"] == split]
        self.zones = np.sort(pd.read_parquet(DEMAND, columns=["pu_zone"])["pu_zone"].unique())
        nz = self.nz = len(self.zones)
        zone_idx = {int(z): i for i, z in enumerate(self.zones)}

        # R[w, h, z]: trips per hour that start in zone z at weekday w, hour h (mean over the days of the split).
        days = d.groupby("weekday")["pickup_date"].nunique().reindex(range(7)).to_numpy()
        g = d.groupby(["weekday", "hour", "pu_zone"])[["trips", "fare_sum", "fare_n"]].sum().reset_index()
        w, h, z = g["weekday"].to_numpy(), g["hour"].to_numpy(), np.searchsorted(self.zones, g["pu_zone"])
        self.R = np.zeros((7, 24, nz))
        self.R[w, h, z] = g["trips"].to_numpy() / days[w]
        overall_fare = g["fare_sum"].sum() / g["fare_n"].sum()
        self.F = np.full((7, 24, nz), overall_fare)
        has_fare = g["fare_n"].to_numpy() > 0
        self.F[w[has_fare], h[has_fare], z[has_fare]] = (g["fare_sum"] / g["fare_n"]).to_numpy()[has_fare]

        # Transitions of this split: dropoff distribution P[w, h, x, k] and mean durations in hours.
        t = pd.read_parquet(TRANSITIONS)
        t = t[t["is_test"] == (split == "test")]
        pu = np.searchsorted(self.zones, t["pu_zone"].to_numpy())
        do_known = t["do_zone"].isin(self.zones).to_numpy()
        do = np.where(do_known, np.searchsorted(self.zones, t["do_zone"].to_numpy()), pu)  # excluded dropoff: stay
        counts = np.zeros((7, 24, nz, nz), dtype=np.float32)
        np.add.at(counts, (t["weekday"].to_numpy(), t["hour"].to_numpy(), pu, do), t["trips"].to_numpy())
        empty = counts.sum(axis=3) == 0
        wi, hi, xi = np.nonzero(empty)
        counts[wi, hi, xi, xi] = 1.0  # a zone with no observed trip: the taxi stays where it is
        self.P_cdf = np.cumsum(counts, axis=3)
        self.P_cdf /= self.P_cdf[..., -1:]

        td = t[do_known & (t["duration_n"] > 0)]
        pu_d = np.searchsorted(self.zones, td["pu_zone"].to_numpy())
        do_d = np.searchsorted(self.zones, td["do_zone"].to_numpy())
        hour_sum = np.zeros((24, nz, nz))
        hour_n = np.zeros((24, nz, nz))
        np.add.at(hour_sum, (td["hour"].to_numpy(), pu_d, do_d), td["duration_sum"].to_numpy())
        np.add.at(hour_n, (td["hour"].to_numpy(), pu_d, do_d), td["duration_n"].to_numpy())
        with np.errstate(invalid="ignore", divide="ignore"):
            dur_hour = hour_sum / hour_n / 3600.0
            dur_pair = hour_sum.sum(axis=0) / hour_n.sum(axis=0) / 3600.0

        # Distances in km (training years). Missing pairs: use the pair duration times the average speed.
        pairs = pd.read_parquet(PAIRS)
        dist = np.full((nz, nz), np.nan)
        ok = pairs["pu_zone"].isin(self.zones) & pairs["do_zone"].isin(self.zones)
        pairs = pairs[ok]
        dist[np.searchsorted(self.zones, pairs["pu_zone"]), np.searchsorted(self.zones, pairs["do_zone"])] = (
            pairs["distance_mean"].to_numpy() * KM_PER_MILE
        )
        both = ~np.isnan(dist) & ~np.isnan(dur_pair)
        self.speed_kmh = float((dist[both] * hour_n.sum(axis=0)[both]).sum() / (dur_pair[both] * hour_n.sum(axis=0)[both]).sum())
        fill = np.isnan(dist) & ~np.isnan(dur_pair)
        self.n_dist_filled = int(fill.sum())
        dist[fill] = dur_pair[fill] * self.speed_kmh
        self.n_dist_missing = int(np.isnan(dist).sum())
        dist[np.isnan(dist)] = np.nanmean(dist)
        np.fill_diagonal(dist, 0.0)
        self.DIST = dist

        # Durations in hours: hourly pair mean, else all-hours pair mean, else distance / average speed.
        dur = np.where(np.isnan(dur_hour), dur_pair[None], dur_hour)
        dur = np.where(np.isnan(dur), (self.DIST / self.speed_kmh)[None], dur)
        self.DUR = dur

        # The 8 nearest zones of each zone (candidate targets for a learned policy).
        d_self = self.DIST + np.diag(np.full(nz, np.inf))
        self.NEIGH = np.argsort(d_self, axis=1)[:, :N_NEIGHBORS]


def stay(env, z, w, h):
    return z


def highest_demand(best):
    """B1: go to the zone with the most trips for this weekday and hour. `best[w, h]` is a zone index."""
    return lambda env, z, w, h: best[w, h]


def best_zones(env_train):
    return env_train.R.argmax(axis=2)


def simulate(env, policy, alpha, n_taxis=3000, horizon_h=24, seed=0):
    """Run n_taxis taxis for horizon_h hours, from a random weekday, hour and zone. Returns totals and per-hour rates."""
    rng = np.random.default_rng(seed)
    n = n_taxis
    start = rng.integers(0, 7 * 24, n).astype(float)  # hours since Monday 00:00
    w0, h0 = (start // 24).astype(int) % 7, (start % 24).astype(int)
    share = env.R[w0, h0].cumsum(axis=1)
    z = np.minimum((share < (rng.random(n) * share[:, -1])[:, None]).sum(axis=1), env.nz - 1)

    t = np.zeros(n)
    revenue, cost, trips = np.zeros(24), np.zeros(24), np.zeros(24)
    while True:
        i = np.flatnonzero(t < horizon_h)
        if i.size == 0:
            break
        tau = start[i] + t[i]
        w, h = (tau // 24).astype(int) % 7, (tau % 24).astype(int)
        x = policy(env, z[i], w, h)
        move = x != z[i]
        np.add.at(cost, h, np.where(move, env.DIST[z[i], x] * COST_PER_KM, 0.0))
        t1 = t[i] + np.where(move, env.DUR[h, z[i], x], 0.0)

        tau1 = start[i] + t1
        w1, h1 = (tau1 // 24).astype(int) % 7, (tau1 % 24).astype(int)
        rem = np.floor(tau1) + 1 - tau1  # time left in the current hour; the rate is constant inside it
        lam = alpha * env.R[w1, h1, x]
        wait = rng.exponential(1.0, i.size) / np.maximum(lam, 1e-12)
        got = (wait < rem) & (t1 + wait < horizon_h)

        z_new, t_new = x.copy(), t1 + rem  # no client this hour: idle until the next hour
        g = np.flatnonzero(got)
        if g.size:
            xg, wg, hg = x[g], w1[g], h1[g]
            np.add.at(revenue, hg, env.F[wg, hg, xg])
            np.add.at(trips, hg, 1.0)
            k = np.minimum((env.P_cdf[wg, hg, xg] < rng.random(g.size)[:, None]).sum(axis=1), env.nz - 1)
            z_new[g] = k
            t_new[g] = t1[g] + wait[g] + env.DUR[hg, xg, k]
        z[i], t[i] = z_new, t_new

    taxi_hours_per_hour = n * horizon_h / 24
    return {
        "net_per_hour": (revenue - cost) / taxi_hours_per_hour,
        "trips_per_hour": trips / taxi_hours_per_hour,
        "cost_per_hour": cost / taxi_hours_per_hour,
        "revenue_per_hour": revenue / taxi_hours_per_hour,
    }


def calibrate_alpha(env, target=TRIPS_PER_HOUR_TARGET, iters=14, **kw):
    """Find alpha so that a taxi that stays put makes `target` trips per hour, averaged over the day (bisection)."""
    lo, hi = 1e-5, 100.0  # above 1 is allowed: see 05-simulator.md
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        rate = simulate(env, stay, mid, **kw)["trips_per_hour"].mean()
        lo, hi = (mid, hi) if rate < target else (lo, mid)
    return float(np.sqrt(lo * hi))
