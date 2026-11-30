"""Fleet simulator at the scale of the real NYC yellow and green fleets. Rules: docs/methodology/02-simulator.md.

One step = one minute. At each step:
  1. trips and empty drives that end free their taxi, which becomes idle in its new zone;
  2. taxis go on or off duty so that the fleet follows its profile (TLC monthly report);
  3. clients appear in each zone (Poisson, at the pickups observed that date and hour), with a destination drawn from
     the observed flows;
  4. waiting clients are matched, oldest first, to an idle taxi of their colour in their zone, then in the nearest zones
     (up to MATCH_RADIUS minutes away); a client who waits more than PATIENCE minutes is lost;
  5. idle taxis whose decision is due ask the policy: stay (action 0) or drive empty to one of the K nearest zones;
  6. every on-duty taxi adds this minute to its busy or empty time.

Every on-duty minute is counted as busy (a client on board) or empty (waiting, driving to a client, or driving to
another zone). The objective of the project is to cut the empty share of the fleet.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DATA, N_ZONES, YEARS

K = 8  # reachable zones for a repositioning move
K_MATCH = 8  # zones searched for a taxi, around the client's zone
MATCH_RADIUS = 10.0  # minutes: a taxi further than this from the client is not sent
PATIENCE = 10  # minutes a client waits before giving up
PICKUP_SAME_ZONE = 3.0  # minutes to reach a client in the taxi's own zone
DECIDE_EVERY = 10  # minutes between two decisions of a taxi that stays idle
DECISION_CHUNKS = 4  # groups in which the taxis that decide in the same minute decide, one group after the other
MAX_MOVE = 20.0  # minutes: moves longer than this are not offered
SHAPE_MIX = 0.5  # on-duty profile = level x (SHAPE_MIX x shape of occupied taxis + (1 - SHAPE_MIX)); an assumption
DUR_SIGMA = 0.3  # spread of a trip's duration around the mean of its zone pair (lognormal)
WARMUP = 60  # minutes simulated before midnight, not measured
IDLE, PICKUP, BUSY, MOVE, OFF = 1, 2, 3, 4, 0


def _acc(shape, idx, w):
    """Sum of the weights w at the multi-indices idx (np.add.at, but fast)."""
    flat = np.ravel_multi_index(tuple(np.asarray(i, dtype="int64") for i in idx), shape)
    return np.bincount(flat, weights=w, minlength=int(np.prod(shape))).reshape(shape).astype("float32")


class City:
    """Demand, flows, travel times and fleet of one split ('train', 'val', 'test'). Features that the policy sees
    (expected demand) come from the train years only, so nothing of the evaluated period leaks into the decisions."""

    def __init__(self, split, data=DATA):
        years = YEARS[split]
        dem = pd.read_parquet(data / "demand.parquet")
        dem["date"] = pd.to_datetime(dem["date"])
        z = np.load(data / "zones.npz")
        self.zones = {k: z[k] for k in z.files}
        nz = N_ZONES

        # pickups per (date, type, hour, zone) of the split
        d = dem[dem.date.dt.year.isin(years)]
        self.dates = np.array(sorted(d.date.unique()))
        di = np.searchsorted(self.dates, d.date.values)
        self.D = _acc((len(self.dates), 2, 24, nz), (di, d.type.values, d.hour.values, d.zone.values - 1), d.n.values)

        # expected pickups per hour, by (type, weekday, hour, zone), from the train years: the policy's forecast
        tr = dem[dem.date.dt.year.isin(YEARS["train"])]
        n_days = tr.groupby(tr.date.dt.dayofweek).date.nunique().reindex(range(7)).values
        self.H = _acc((2, 7, 24, nz), (tr.type.values, tr.date.dt.dayofweek.values, tr.hour.values, tr.zone.values - 1),
                      tr.n.values) / n_days[None, :, None, None].astype("float32")

        # flows of the split: destination CDF and mean duration per (type, daytype, hour, pu, do)
        od = pd.read_parquet(data / "od.parquet")
        o = od[od.year.isin(years)].groupby(["type", "daytype", "hour", "pu", "do"], as_index=False)[["n", "dur_sum"]].sum()
        idx = (o.type.values, o.daytype.values, o.hour.values, o.pu.values - 1, o.do.values - 1)
        cnt = _acc((2, 2, 24, nz, nz), idx, o.n.values)
        dsum = _acc((2, 2, 24, nz, nz), idx, o.dur_sum.values)
        self.TT = self._travel_times(od[od.year.isin(YEARS["train"])])
        with np.errstate(invalid="ignore", divide="ignore"):
            self.DUR = np.where(cnt > 0, dsum / cnt, self.TT[None, None]).astype("float32")
        tot = cnt.sum(-1, keepdims=True)
        # a client only appears where the split has trips at that daytype and hour, so tot > 0 wherever it is used
        self.CDF = (cnt.cumsum(-1) / np.maximum(tot, 1)).astype("float32")
        self.CDF[..., -1] = 1.0  # guards against rounding

        # neighbours, sorted by mean travel time; moves longer than MAX_MOVE are masked
        tt = self.TT.mean(0)
        order = np.argsort(tt + np.eye(nz) * 1e9, axis=1)
        self.NBR = order[:, :K]
        self.NBR_MATCH = np.concatenate([np.arange(nz)[:, None], order[:, :K_MATCH]], axis=1)
        # green taxis may only pick up where green pickups exist (outside Manhattan's core and the airports)
        green_daily = self.H[1].sum((0, 1)) / 7
        self.ALLOWED = np.stack([np.ones(nz, bool), green_daily >= 0.5])

        # fleet: taxis on duty per (type, year, weekday, hour)
        fl = pd.read_csv(data / "fleet.csv")
        self.level = fl.groupby(["type", "year"]).on_road.mean().to_dict()
        self.occupancy = fl.groupby(["type", "year"]).occupancy.mean().to_dict()
        occ = np.zeros((2, 7, 24))  # taxis carrying a client = pickups per hour x mean trip time
        for w in range(7):
            dt = int(w >= 5)
            occ[:, w] = (self.H[:, w] * self._mean_dur(cnt[:, dt], dsum[:, dt])).sum(-1) / 60
        shape = occ / occ.mean(axis=(1, 2), keepdims=True)
        self.SHAPE = SHAPE_MIX * shape + (1 - SHAPE_MIX)

    @staticmethod
    def dates_of(split, data=DATA):
        """The days of a split, as in City(split).dates, without building the city."""
        d = pd.to_datetime(pd.read_parquet(data / "demand.parquet", columns=["date"]).date.unique())
        return np.array(sorted(d[np.isin(d.year, YEARS[split])]))

    def _mean_dur(self, cnt, dsum):
        """Mean trip duration out of each zone, per (type, hour, zone)."""
        n, s = cnt.sum(-1), dsum.sum(-1)
        return np.where(n > 0, s / np.maximum(n, 1), 15.0)

    def _travel_times(self, od):
        """Minutes from zone to zone by hour, for an empty drive. Observed mean duration of loaded trips when the pair has
        at least 3 trips; otherwise straight-line distance at the median straight-line speed of that hour, + 2 minutes."""
        nz = N_ZONES
        g = od.groupby(["hour", "pu", "do"], as_index=False)[["n", "dur_sum"]].sum()
        g = g[(g.n >= 3) & (g.pu != g.do)]
        cx, cy = self.zones["cx"], self.zones["cy"]
        dist = np.hypot(cx[:, None] - cx[None], cy[:, None] - cy[None])  # feet
        tt = np.full((24, nz, nz), np.nan, "float32")
        mean = (g.dur_sum / g.n).values
        tt[g.hour.values, g.pu.values - 1, g.do.values - 1] = mean
        speed = pd.Series(dist[g.pu.values - 1, g.do.values - 1] / mean).groupby(g.hour.values).median()  # feet/min
        fill = dist[None] / speed.reindex(range(24)).values[:, None, None] + 2
        tt = np.where(np.isnan(tt), fill, tt)
        tt[:, np.arange(nz), np.arange(nz)] = PICKUP_SAME_ZONE
        return np.maximum(tt, 1).astype("float32")

    def fleet_size(self, ctype, year, weekday, hour):
        lv = self.level  # a year after the last report uses the last year reported
        y = year if (ctype, year) in lv else max(yy for (t, yy) in lv if t == ctype)
        return lv[(ctype, y)] * self.SHAPE[ctype, weekday, hour]


@dataclass
class Result:
    busy: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))  # taxi-minutes with a client, by type and hour
    empty: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))  # waiting + empty driving
    drive: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))  # empty driving only (to a client or a zone)
    arrived: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))
    served: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))
    wait: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))  # summed minutes clients waited before pickup
    moves: np.ndarray = field(default_factory=lambda: np.zeros((2, 24)))

    def summary(self, ctype=None):
        s = slice(None) if ctype is None else ctype
        b, e = self.busy[s].sum(), self.empty[s].sum()
        return {"empty_share": e / max(b + e, 1), "drive_share": self.drive[s].sum() / max(b + e, 1),
                "served_share": self.served[s].sum() / max(self.arrived[s].sum(), 1),
                "wait_min": self.wait[s].sum() / max(self.served[s].sum(), 1),
                "moves_per_taxi_hour": self.moves[s].sum() / max(b + e, 1) * 60, "taxi_hours": (b + e) / 60}


class FleetSim:
    """One simulated day. `policy(sim, idx) -> actions` is called for the idle taxis `idx` whose decision is due."""

    def __init__(self, city, date_index, policy, seed=0, demand_scale=1.0, fleet_scale=1.0, warmup=WARMUP):
        self.c, self.policy, self.rng = city, policy, np.random.default_rng(seed)
        # clients (arrivals, destinations, trip durations) have their own generator: with the same seed, every policy
        # meets exactly the same clients, whatever it decides
        self.drng = np.random.default_rng([seed, 1])
        self.date = pd.Timestamp(city.dates[date_index])
        self.di, self.w, self.year = date_index, self.date.dayofweek, self.date.year
        self.daytype = int(self.w >= 5)
        self.demand_scale, self.fleet_scale = demand_scale, fleet_scale
        peak = [max(city.fleet_size(c, self.year, w, h) for w in range(7) for h in range(24)) for c in (0, 1)]
        n = [int(np.ceil(p * fleet_scale * 1.1)) + 5 for p in peak]
        self.n = sum(n)
        self.type = np.repeat([0, 1], n).astype("int8")
        self.state = np.zeros(self.n, "int8")  # all off duty at first
        self.zone = np.zeros(self.n, "int16")
        self.t_free = np.zeros(self.n)  # end of the current pickup drive, trip or move
        self.t_pick = np.zeros(self.n)  # end of the drive to the client
        self.pick_zone = np.zeros(self.n, "int16")
        self.dest = np.zeros(self.n, "int16")  # zone where the current task ends
        self.seg = np.zeros((self.n, 4))  # for drawing: from zone, to zone, start, end of the current motion
        self.next_dec = np.full(self.n, np.inf)
        self.empty_min = np.zeros(self.n)  # cumulated, used for the rewards
        self.busy_min = np.zeros(self.n)
        self.move_min = np.zeros(self.n)
        self.q_zone = np.zeros(0, "int16")  # waiting clients
        self.q_type = np.zeros(0, "int8")
        self.q_dest = np.zeros(0, "int16")
        self.q_t = np.zeros(0)
        self.q_noise = np.zeros(0)  # duration factor of the client's trip, drawn when the client appears
        self.recent = np.zeros((2, N_ZONES))  # pickups of the last ~30 minutes (exponential decay)
        self.lost = np.zeros((2, N_ZONES))  # clients who gave up in the last ~30 minutes (exponential decay)
        self.t = -warmup
        self.res = Result()
        self.on_off = getattr(policy, "on_off", None)  # hook: the trainer closes the transitions of taxis going off duty

    # ---- helpers
    @property
    def hour(self):
        return int(self.t // 60) % 24

    def idle_counts(self):
        m = self.state == IDLE
        return np.stack([np.bincount(self.zone[m & (self.type == c)], minlength=N_ZONES) for c in (0, 1)])

    def queue_counts(self):
        return np.stack([np.bincount(self.q_zone[self.q_type == c], minlength=N_ZONES) for c in (0, 1)])

    def inbound_counts(self, horizon=15):
        m = ((self.state == BUSY) | (self.state == MOVE) | (self.state == PICKUP)) & (self.t_free <= self.t + horizon)
        return np.stack([np.bincount(self.dest[m & (self.type == c)], minlength=N_ZONES) for c in (0, 1)])

    # ---- one minute
    def step(self):
        c, t, rng, h = self.c, self.t, self.rng, self.hour
        measured = t >= 0
        hd = h  # hour of the demand (the warm-up uses hour 23 of the same date)

        # 1. tasks that end
        p = np.flatnonzero((self.state == PICKUP) & (self.t_pick <= t))
        self.state[p] = BUSY
        self.seg[p] = np.stack([self.pick_zone[p], self.dest[p], self.t_pick[p], self.t_free[p]], 1)
        f = np.flatnonzero(((self.state == BUSY) | (self.state == MOVE)) & (self.t_free <= t))
        self.state[f], self.zone[f] = IDLE, self.dest[f]
        self.seg[f] = np.stack([self.dest[f], self.dest[f], self.t_free[f], self.t_free[f]], 1)
        self.next_dec[f] = t

        # 2. on / off duty
        for ct in (0, 1):
            want = int(round(c.fleet_size(ct, self.year, self.w, h) * self.fleet_scale))
            mine = self.type == ct
            on = np.flatnonzero(mine & (self.state != OFF))
            if on.size > want:
                idle = np.flatnonzero(mine & (self.state == IDLE))
                off = rng.choice(idle, min(on.size - want, idle.size), replace=False)
                if self.on_off is not None and off.size:
                    self.on_off(self, off)
                self.state[off], self.next_dec[off] = OFF, np.inf
            elif on.size < want:
                new = np.flatnonzero(mine & (self.state == OFF))[: want - on.size]
                share = c.D[self.di, ct, hd].cumsum() + 1e-6 * np.arange(1, N_ZONES + 1)
                self.zone[new] = np.minimum(np.searchsorted(share, rng.random(new.size) * share[-1]), N_ZONES - 1)
                self.state[new], self.next_dec[new] = IDLE, t
                self.seg[new] = np.stack([self.zone[new], self.zone[new], np.full(new.size, t), np.full(new.size, t)], 1)

        # 3. new clients
        lam = c.D[self.di, :, hd] * (self.demand_scale / 60)
        k = self.drng.poisson(lam)  # (2, zones)
        if k.sum():
            ct, z = np.nonzero(k)
            ct, z = np.repeat(ct, k[ct, z]), np.repeat(z, k[ct, z])
            cdf = c.CDF[ct, self.daytype, hd, z]
            dest = np.minimum((cdf < self.drng.random(z.size)[:, None]).sum(1), N_ZONES - 1)
            self.q_zone = np.concatenate([self.q_zone, z.astype("int16")])
            self.q_type = np.concatenate([self.q_type, ct.astype("int8")])
            self.q_dest = np.concatenate([self.q_dest, dest.astype("int16")])
            self.q_t = np.concatenate([self.q_t, np.full(z.size, t, float)])
            self.q_noise = np.concatenate([self.q_noise, self.drng.lognormal(-DUR_SIGMA ** 2 / 2, DUR_SIGMA, z.size)])
            if measured:
                np.add.at(self.res.arrived[:, h], ct, 1)
            np.add.at(self.recent, (ct, z), 1)
        self.recent *= np.exp(-1 / 30)
        self.lost *= np.exp(-1 / 30)

        # 4. matching, ring by ring around the client's zone
        if self.q_zone.size:
            self._match(t, h, measured)

        # 5. decisions
        d = np.flatnonzero((self.state == IDLE) & (self.next_dec <= t))
        if d.size:
            # the taxis that decide in this minute do it in DECISION_CHUNKS groups, in random order: a group sees the
            # moves of the previous ones (idle and incoming taxis are recounted), so they do not all pick the same zone
            for dg in np.array_split(rng.permutation(d), min(DECISION_CHUNKS, d.size)):
                a = np.asarray(self.policy(self, dg))
                mv = a > 0
                self.next_dec[dg[~mv]] = t + DECIDE_EVERY
                if mv.any():
                    m = dg[mv]
                    to = c.NBR[self.zone[m], a[mv] - 1]
                    dur = c.TT[h, self.zone[m], to]
                    self.state[m], self.dest[m], self.t_free[m] = MOVE, to, t + dur
                    self.seg[m] = np.stack([self.zone[m], to, np.full(m.size, t), t + dur], 1)
                    self.next_dec[m] = np.inf
                    if measured:
                        np.add.at(self.res.moves[:, h], self.type[m], 1)

        # 6. accounting of this minute
        on = self.state != OFF
        busy = self.state == BUSY
        drive = (self.state == PICKUP) | (self.state == MOVE)
        self.busy_min += busy
        self.empty_min += on & ~busy
        self.move_min += self.state == MOVE  # repositioning drives only (not the drive to a client)
        if measured:
            for ct in (0, 1):
                mine = self.type == ct
                self.res.busy[ct, h] += (busy & mine).sum()
                self.res.empty[ct, h] += (on & ~busy & mine).sum()
                self.res.drive[ct, h] += (drive & mine).sum()
        self.t += 1

    def _match(self, t, h, measured):
        c, rng = self.c, self.rng
        order = np.argsort(self.q_t, kind="stable")  # oldest first
        qz, qt, qd, q0, qn = (self.q_zone[order], self.q_type[order], self.q_dest[order], self.q_t[order],
                              self.q_noise[order])
        left = np.ones(qz.size, bool)
        # idle taxis sorted once by (colour, zone), in random order inside a zone; taxis are taken from the front
        idle = np.flatnonzero(self.state == IDLE)
        tkey = self.type[idle].astype(int) * N_ZONES + self.zone[idle]
        o = np.lexsort((rng.random(idle.size), tkey))
        idle, tkey = idle[o], tkey[o]
        count = np.bincount(tkey, minlength=2 * N_ZONES)
        first = np.cumsum(count) - count
        taken = np.zeros(2 * N_ZONES, int)
        for ring in range(K_MATCH + 1):
            if taken.sum() == idle.size or not left.any():
                break
            cand = np.flatnonzero(left)
            cz = c.NBR_MATCH[qz[cand], ring]
            ok = c.TT[h, cz, qz[cand]] <= MATCH_RADIUS
            cand, cz = cand[ok], cz[ok]
            if cand.size == 0:
                continue
            ckey = qt[cand].astype(int) * N_ZONES + cz
            o = np.argsort(ckey, kind="stable")  # keeps oldest-first inside each key
            ck = ckey[o]
            rank = np.arange(ck.size) - np.searchsorted(ck, ck, "left")
            hit = rank < count[ck] - taken[ck]
            if not hit.any():
                continue
            ci = cand[o][hit]  # matched clients (positions in the sorted queue)
            ti = idle[first[ck[hit]] + taken[ck[hit]] + rank[hit]]  # their taxis
            taken += np.bincount(ck[hit], minlength=2 * N_ZONES)
            pick = c.TT[h, self.zone[ti], qz[ci]]
            dur = c.DUR[qt[ci], self.daytype, h, qz[ci], qd[ci]] * qn[ci]
            dur = np.maximum(dur, 1)
            self.state[ti], self.pick_zone[ti], self.dest[ti] = PICKUP, qz[ci], qd[ci]
            self.t_pick[ti], self.t_free[ti] = t + pick, t + pick + dur
            self.seg[ti] = np.stack([self.zone[ti], qz[ci], np.full(ti.size, t), t + pick], 1)
            self.next_dec[ti] = np.inf
            left[ci] = False
            if measured:  # only clients who arrived after midnight, as for `arrived`
                m = q0[ci] >= 0
                np.add.at(self.res.served[:, h], qt[ci][m], 1)
                np.add.at(self.res.wait[:, h], qt[ci][m], (t - q0[ci] + pick)[m])
        keep = left & (t - q0 < PATIENCE)
        gone = left & ~keep
        if gone.any():
            np.add.at(self.lost, (qt[gone], qz[gone]), 1)
        self.q_zone, self.q_type, self.q_dest, self.q_t, self.q_noise = qz[keep], qt[keep], qd[keep], q0[keep], qn[keep]

    def run(self, until=24 * 60):
        while self.t < until:
            self.step()
        return self.res
