"""B3 flow: a central dispatcher that moves idle taxis from zones with too many to zones with too few (no learning).

Every minute where some idle taxis must decide, the dispatcher looks at the whole fleet of each colour at once:
  1. Expected clients in each zone over the next `horizon` minutes: the forecast (train-years mean for this weekday and
     hour, blended with the next hour when the horizon crosses it), corrected by what the day shows so far (clients of
     the last ~30 minutes against the forecast, for the whole colour and, shrunk towards it, for each zone), plus the
     clients already waiting there and the clients who gave up there recently.
  2. Taxis that will be there: idle taxis now plus taxis that end a trip or a move there within the horizon.
  3. The value of the n-th taxi in a zone is the chance that the zone gets at least n clients (a Poisson count with the
     expected number above). So a taxi is worth almost 1 where clients outnumber taxis, and almost 0 where taxis already
     outnumber clients.
  4. A taxi may only drive to one of its K nearest zones (same limits as the other policies: green taxis outside
     Manhattan's core and the airports, no move over MAX_MOVE minutes), but it decides again when it arrives, so a zone
     short of taxis far away can still be reached in a few hops. Each zone therefore gets a value for one more taxi:
     the best of its own value (step 3) and, up to `hops` hops away, the value of a zone it can drive on to, minus the
     cost of the drive (`drive_cost` per minute + `min_gain` per move). This is a shortest-path (Bellman) computation
     on the graph of nearest zones.
  5. The gain of moving a deciding taxi = value of the zone it drives to - cost of the drive - its value where it is.
     Moves are made in rounds, largest gains first. Inside a round, the r-th taxi sent to the same final destination
     is worth what the r-th extra taxi there is worth (less and less), and the r-th taxi taken from the same zone
     costs what the r-th taxi leaving it is worth (more and more); a move is kept only while its gain stays positive.
     After each round the taxi counts are updated (a moved taxi counts at its final destination) and the values are
     recomputed. It stops when no move gains anything; the other taxis stay.
This is a greedy solution of a transport (min-cost flow) problem: idle taxis flow from where they are worth little to
where clients will lack a taxi, along the cheapest paths. The plan is made once per minute for all the taxis that
decide in that minute, and read by each decision group (sim.DECISION_CHUNKS).
"""
import numpy as np

from .sim import IDLE, MAX_MOVE

# TAIL[r, m] = P(N >= m) for N ~ Poisson(_LAM[r]): the value of the m-th taxi in a zone expecting _LAM[r] clients.
# Computed once, on a grid even in sqrt(expected clients) (step _SQ); m beyond the table is worth 0.
_SQ = 0.02
_LAM = (np.arange(1001) * _SQ) ** 2
_M = np.arange(601)
_PMF = np.exp(_M * np.log(np.maximum(_LAM, 1e-12))[:, None] - _LAM[:, None]
              - np.concatenate([[0.0], np.cumsum(np.log(_M[1:]))]))
TAIL = np.concatenate([np.ones((_LAM.size, 1)), np.clip(1 - _PMF.cumsum(1), 0, 1), np.zeros((_LAM.size, 1))], 1)


def _rank(keys):
    """Rank of each element among the elements with the same key, in the current order (0 for the first)."""
    o = np.argsort(keys, kind="stable")
    r = np.empty(keys.size, int)
    r[o] = np.arange(keys.size) - np.searchsorted(keys[o], keys[o])
    return r


def _plan(sim, horizon, drive_cost, min_gain, lost_weight, prior, hops):
    """-> actions (sim.n,) for every taxi deciding at this minute (0 for the others)."""
    c, h, w, t = sim.c, sim.hour, sim.w, sim.t
    act = np.zeros(sim.n, int)
    d = np.flatnonzero((sim.state == IDLE) & (sim.next_dec <= t))
    if d.size == 0:
        return act

    # 1. expected clients per (colour, zone) over the horizon
    nh, nw = (h + 1) % 24, (w + (h == 23)) % 7
    nxt = np.clip((t % 60 + horizon - 60) / horizon, 0, 1)
    rate = ((1 - nxt) * c.H[:, w, h] + nxt * c.H[:, nw, nh]) / 60  # clients per minute
    expect = c.H[:, w, h] / 60 / (1 - np.exp(-1 / 30))  # what sim.recent should hold at this hour
    rho = sim.recent.sum(1, keepdims=True) / np.maximum(expect.sum(1, keepdims=True), 1e-9)
    rho_z = (sim.recent + prior * rho) / (expect + prior)  # zone ratio, shrunk towards the colour ratio
    dem = rate * rho_z * horizon + sim.queue_counts() + lost_weight * sim.lost
    # 2. taxis there within the horizon (the deciding taxis are among the idle ones); from here on a node is a
    # (colour, zone) pair, node = colour * nz + zone
    nc, nz = dem.shape
    s = (sim.idle_counts() + sim.inbound_counts(horizon)).ravel().astype(int)
    row = np.minimum(np.rint(np.sqrt(dem.ravel()) / _SQ), len(_LAM) - 1).astype(int)
    top = TAIL.shape[1] - 1

    # moves allowed from every node (same limits as policies.features), their cost (inf if not allowed)
    tt = c.TT[h, np.arange(nz)[:, None], c.NBR]  # (nz, K)
    nb = (np.arange(nc)[:, None, None] * nz + c.NBR[None]).reshape(-1, c.NBR.shape[1])  # (nodes, K)
    ok = (c.ALLOWED[:, c.NBR] & (tt <= MAX_MOVE)).reshape(nb.shape)
    hop = np.where(ok, np.tile(drive_cost * tt + min_gain, (nc, 1)), np.inf)
    ar = np.arange(nb.shape[0])

    # 3. deciding taxis grouped by node; rounds of moves with the largest gains until no move gains anything
    key = sim.type[d].astype(int) * nz + sim.zone[d]
    o = np.argsort(key, kind="stable")
    d, key = d[o], key[o]
    gn, start, left = np.unique(key, return_index=True, return_counts=True)
    moves = np.zeros((gn.size, nb.shape[1]), int)
    while True:
        # W = value of one more taxi at each node, counting that it can drive on (up to `hops` moves) to a node that
        # needs it more: W = max(value here, best neighbour W - cost of the hop); T = the node where it ends up
        W = TAIL[row, np.minimum(s + 1, top)].astype(float)
        T = ar
        for _ in range(hops):
            v = W[nb] - hop
            k = v.argmax(1)
            best = v[ar, k]
            up = best > W
            T, W = np.where(up, T[nb[ar, k]], T), np.where(up, best, W)
        here = TAIL[row[gn], np.minimum(s[gn], top)]  # value of a deciding taxi where it is
        gain = W[nb[gn]] - hop[gn] - here[:, None]
        gain[left == 0] = -np.inf
        flat = np.flatnonzero(gain > 0)
        if flat.size == 0:
            break
        flat = flat[np.argsort(-gain.ravel()[flat], kind="stable")]
        g, k = np.divmod(flat, nb.shape[1])
        gain, end = gain.ravel()[flat], T[nb[gn[g], k]]
        # several moves to one destination (or from one origin) in a round: the r-th one is worth what the r-th extra
        # taxi there is worth (or costs what the r-th taxi leaving is worth), so its gain is lowered accordingly
        r = _rank(end)
        gain -= TAIL[row[end], np.minimum(s[end] + 1, top)] - TAIL[row[end], np.minimum(s[end] + 1 + r, top)]
        g, k, end, gain = g[gain > 0], k[gain > 0], end[gain > 0], gain[gain > 0]
        r, o = _rank(g), gn[g]
        gain -= TAIL[row[o], np.minimum(np.maximum(s[o] - r, 0), top)] - TAIL[row[o], np.minimum(s[o], top)]
        sel = (gain > 0) & (r < left[g])
        g, k, end = g[sel], k[sel], end[sel]
        np.subtract.at(s, gn[g], 1)
        np.add.at(s, end, 1)  # a moved taxi is counted where it ends up
        np.subtract.at(left, g, 1)
        np.add.at(moves, (g, k), 1)

    # the last taxis of each group take the moves (their order inside a zone is random: sim's permutation)
    for g, k in zip(*np.nonzero(moves)):
        n0 = start[g] + left[g] + moves[g, :k].sum()
        act[d[n0:n0 + moves[g, k]]] = k + 1
    return act


def flow(sim, idx, horizon=12, drive_cost=0.01, min_gain=0.05, lost_weight=1.0, prior=10.0, hops=6):
    """B3 policy: idle taxis `idx` -> actions (0 = stay, k = drive to c.NBR[zone, k - 1])."""
    plan = getattr(sim, "_flow_plan", None)
    if plan is None or plan[0] != sim.t:
        plan = (sim.t, _plan(sim, horizon, drive_cost, min_gain, lost_weight, prior, hops))
        sim._flow_plan = plan
    return plan[1][idx]


def _self_check(hours=3):
    """Runs a few hours of a validation day; checks every move is allowed and that some taxis move."""
    import time

    from .policies import features
    from .sim import City, FleetSim

    seen = {"n": 0, "moves": 0}

    def checked(sim, idx):
        a = flow(sim, idx)
        _, _, mask = features(sim, idx)
        assert a.shape == idx.shape and (a >= 0).all() and mask[np.arange(idx.size), a].all(), "move not allowed"
        seen["n"] += idx.size
        seen["moves"] += int((a > 0).sum())
        return a

    city = City("val")
    t0 = time.time()
    r = FleetSim(city, 100, checked, seed=1).run(until=hours * 60)
    assert seen["n"] > 0 and 0 < seen["moves"] < seen["n"], seen
    print(f"ok: {seen['n']} decisions, {seen['moves']} moves in {time.time() - t0:.1f} s;", r.summary())


if __name__ == "__main__":
    _self_check()
