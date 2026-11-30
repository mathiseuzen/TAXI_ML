"""What an idle taxi sees (features) and the three rules the learned model is compared with.

Action 0 = stay; action k (1..K) = drive empty to the k-th nearest zone (sim.City.NBR).
Features of a taxi, for its zone and its K nearest zones (9 candidates):
  expected pickups this hour and next hour (train-years mean, the forecast), idle taxis of its colour there,
  waiting clients, pickups of the last ~30 minutes, taxis about to free up there (within 15 min), drive time,
  whether the move is allowed (green taxis, moves over MAX_MOVE minutes), clients lost there in the last ~30 minutes,
  and the B2 pressure (expected clients in 30 min per competing taxi);
plus time of day (sin, cos), weekday (one-hot) and colour.
"""
import numpy as np

from .sim import MAX_MOVE

N_CAND = 9
N_PER = 10
N_PER_V1 = 8  # features per candidate of the run-1 model (the first 8 of the list)
N_FEAT = N_CAND * N_PER + 10


def features(sim, idx):
    """-> x (n, N_FEAT) float32, zone (n,) int, mask (n, N_CAND) bool of the allowed actions."""
    c, h = sim.c, sim.hour
    z, ct = sim.zone[idx].astype(int), sim.type[idx].astype(int)
    cand = np.concatenate([z[:, None], c.NBR[z]], axis=1)
    cc = ct[:, None]
    nh, nw = (h + 1) % 24, (sim.w + (h == 23)) % 7
    tt = c.TT[h, z[:, None], cand]
    tt[:, 0] = 0
    mask = c.ALLOWED[cc, cand] & (tt <= MAX_MOVE)
    mask[:, 0] = True
    idle, queue, inbound = sim.idle_counts()[cc, cand], sim.queue_counts()[cc, cand], sim.inbound_counts()[cc, cand]
    pressure = (c.H[cc, sim.w, h, cand] * 0.5 + queue) / np.maximum(idle + inbound + (np.arange(N_CAND) > 0), 1)
    per = np.stack([np.log1p(c.H[cc, sim.w, h, cand]), np.log1p(c.H[cc, nw, nh, cand]),
                    np.log1p(idle), np.log1p(queue), np.log1p(sim.recent[cc, cand]), np.log1p(inbound),
                    tt / 30, mask, np.log1p(sim.lost[cc, cand]), np.log1p(pressure)], axis=-1)
    a = 2 * np.pi * (sim.t % 1440) / 1440
    glob = np.zeros((idx.size, 10), "float32")
    glob[:, 0], glob[:, 1] = np.sin(a), np.cos(a)
    glob[:, 2 + sim.w] = 1
    glob[:, 9] = ct
    return np.concatenate([per.reshape(idx.size, -1), glob], axis=1).astype("float32"), z, mask


def stay(sim, idx):
    """B0: the taxi waits where its last client left it."""
    return np.zeros(idx.size, int)


def hotspot(sim, idx):
    """B1: go to the reachable zone with the most expected pickups this hour (ignores the other taxis)."""
    c, h = sim.c, sim.hour
    z, ct = sim.zone[idx].astype(int), sim.type[idx].astype(int)
    cand = np.concatenate([z[:, None], c.NBR[z]], axis=1)
    _, _, mask = features(sim, idx)
    score = np.where(mask, c.H[ct[:, None], sim.w, h, cand], -1)
    return score.argmax(1)


def balance(sim, idx, horizon=30, min_gain=0.15, drive_penalty=0.02, temp=0.05):
    """B2: supply-demand rule. Expected clients per competing taxi in the next `horizon` minutes, in each reachable
    zone, minus a cost per minute of drive; move when the best zone beats staying by `min_gain`. Sampled with a small
    temperature, so the taxis of a zone that decide in the same minute do not all go to the same place."""
    c, h = sim.c, sim.hour
    z, ct = sim.zone[idx].astype(int), sim.type[idx].astype(int)
    cand = np.concatenate([z[:, None], c.NBR[z]], axis=1)
    cc = ct[:, None]
    tt = c.TT[h, z[:, None], cand]
    tt[:, 0] = 0
    _, _, mask = features(sim, idx)
    clients = c.H[cc, sim.w, h, cand] * horizon / 60 + sim.queue_counts()[cc, cand]
    taxis = sim.idle_counts()[cc, cand] + sim.inbound_counts()[cc, cand] + (np.arange(9) > 0)  # + itself if it moves
    u = clients / np.maximum(taxis, 1) - drive_penalty * tt
    u[:, 1:] -= min_gain
    u = np.where(mask, u, -np.inf)
    g = sim.rng.gumbel(size=u.shape) * temp
    return (u + g).argmax(1)


BASELINES = {"B0 stay": stay, "B1 hotspot": hotspot, "B2 balance": balance}
