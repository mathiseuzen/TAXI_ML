"""Train the shared Q-network on simulated days of the train years; keep the version with the lowest empty share on
fixed days of the validation year. Method: docs/methodology/03-model.md.

Usage: python -m taxi.train --days 500            (Kaggle GPU: roughly 10-20 s per simulated day, to be measured)
       python -m taxi.train --days 2 --val-days 1 --eval-every 1   (smoke test)
Writes to TAXI_OUT: dqn_best.npz (numpy weights, used by evaluate and the map), dqn_last.pt, train_log.csv.

Each decision of a taxi starts a transition that ends at its next decision (semi-Markov): reward = minus the empty
hours of that taxi in between (+ --move-penalty x its hours of repositioning drive), discount = gamma ** (hours elapsed). A taxi that goes off duty is cut, not ended
(its last transition bootstraps on the value of the state it left in).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import OUT
from .evaluate import _init, _run, spread
from .model import build_net, export
from .policies import N_CAND, N_FEAT, features
from .sim import City, FleetSim


class Replay:
    """Ring buffer of transitions, kept on the training device."""

    def __init__(self, cap, device):
        import torch
        f16, dev = torch.float16, device
        self.x = torch.zeros(cap, N_FEAT, dtype=f16, device=dev)
        self.x2 = torch.zeros(cap, N_FEAT, dtype=f16, device=dev)
        self.z = torch.zeros(cap, dtype=torch.long, device=dev)
        self.z2 = torch.zeros(cap, dtype=torch.long, device=dev)
        self.a = torch.zeros(cap, dtype=torch.long, device=dev)
        self.m2 = torch.zeros(cap, N_CAND, dtype=torch.bool, device=dev)
        self.r = torch.zeros(cap, device=dev)
        self.dt = torch.zeros(cap, device=dev)
        self.done = torch.zeros(cap, device=dev)
        self.cap, self.i, self.size, self.dev = cap, 0, 0, dev

    def add(self, x, z, a, r, x2, z2, m2, dt, done):
        import torch
        n = len(a)
        if n == 0:
            return
        j = (self.i + np.arange(n)) % self.cap
        j = torch.as_tensor(j, device=self.dev)
        t = lambda v, dtype=None: torch.as_tensor(v, device=self.dev, dtype=dtype)
        self.x[j], self.x2[j] = t(x, torch.float16), t(x2, torch.float16)
        self.z[j], self.z2[j], self.a[j] = t(z, torch.long), t(z2, torch.long), t(a, torch.long)
        self.m2[j], self.r[j], self.dt[j], self.done[j] = t(m2), t(r, torch.float32), t(dt, torch.float32), t(done, torch.float32)
        self.i, self.size = (self.i + n) % self.cap, min(self.size + n, self.cap)

    def sample(self, n):
        import torch
        j = torch.randint(0, self.size, (n,), device=self.dev)
        return (self.x[j].float(), self.z[j], self.a[j], self.r[j], self.x2[j].float(), self.z2[j], self.m2[j],
                self.dt[j], self.done[j])


class Agent:
    """Epsilon-greedy policy that also records the transitions of every taxi."""

    def __init__(self, net, replay, device, move_penalty=0.0):
        self.net, self.replay, self.device, self.eps = net, replay, device, 1.0
        self.move_penalty = move_penalty

    def begin(self, sim):
        n = sim.n
        self.pend = np.zeros(n, bool)
        self.px, self.pz = np.zeros((n, N_FEAT), "float32"), np.zeros(n, int)
        self.pa, self.pt, self.pe, self.pm = np.zeros(n, int), np.zeros(n), np.zeros(n), np.zeros(n)

    def _close(self, sim, idx, x2, z2, m2, done):
        p = self.pend[idx]
        i = idx[p]
        if i.size:
            r = -(sim.empty_min[i] - self.pe[i] + self.move_penalty * (sim.move_min[i] - self.pm[i])) / 60
            dt = (sim.t - self.pt[i]) / 60
            self.replay.add(self.px[i], self.pz[i], self.pa[i], r, x2[p], z2[p], m2[p], dt, np.full(i.size, float(done)))
        self.pend[idx] = False

    def on_off(self, sim, idx):
        # Going off duty is drawn at random among idle taxis, not chosen by the taxi: a cut, not an end. Ending the
        # episode there (value 0, all rewards being negative) would make staying idle look good when the fleet shrinks.
        x, z, mask = features(sim, idx)
        self._close(sim, idx, x, z, mask, False)

    def __call__(self, sim, idx):
        import torch
        x, z, mask = features(sim, idx)
        self._close(sim, idx, x, z, mask, False)
        with torch.no_grad():
            q = self.net(torch.as_tensor(x, device=self.device), torch.as_tensor(z, device=self.device),
                         torch.as_tensor(mask, device=self.device)).cpu().numpy()
        a = q.argmax(1)
        rnd = sim.rng.random(idx.size) < self.eps
        if rnd.any():  # a random allowed action
            g = np.where(mask[rnd], sim.rng.random((rnd.sum(), N_CAND)), -1)
            a[rnd] = g.argmax(1)
        self.pend[idx], self.px[idx], self.pz[idx], self.pa[idx] = True, x, z, a
        self.pt[idx], self.pe[idx], self.pm[idx] = sim.t, sim.empty_min[idx], sim.move_min[idx]
        return a


def evaluate(pool, path, days, seed=1000):
    """Fleet empty share and served share of the model file over the given validation days (both colours, weighted
    by taxi-hours), one day per worker of `pool`."""
    jobs = [("model", str(path), di, seed + k, 1.0, 1.0) for k, di in enumerate(days)]
    rs = [r for _, _, r in pool.map(_run, jobs)]
    busy, empty = sum(r.busy.sum() for r in rs), sum(r.empty.sum() for r in rs)
    return empty / (busy + empty), sum(r.served.sum() for r in rs) / max(sum(r.arrived.sum() for r in rs), 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=500, help="simulated training days")
    ap.add_argument("--val-days", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=0.8, help="discount per hour")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=1, help="gradient steps per simulated minute")
    ap.add_argument("--buffer", type=int, default=2_000_000)
    ap.add_argument("--eps", type=float, nargs=2, default=(0.5, 0.02), help="random-action rate, start and end")
    ap.add_argument("--tau", type=float, default=0.005, help="soft update of the target network")
    ap.add_argument("--move-penalty", type=float, default=0.0,
                    help="extra weight of a minute of repositioning drive in the reward (run 2 tried 0.5)")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="processes for the validation days")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device {device}; loading cities ...", flush=True)
    train = City("train")
    val_days = spread(len(City.dates_of("val")), a.val_days, seed=7)
    pool = ProcessPoolExecutor(a.workers, initializer=_init, initargs=("val",))

    net, target = build_net().to(device), build_net().to(device)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    replay = Replay(a.buffer, device)
    agent = Agent(net, replay, device, a.move_penalty)
    rng = np.random.default_rng(a.seed)
    log, best = [], np.inf

    def learn():
        x, z, act, r, x2, z2, m2, dt, done = replay.sample(a.batch)
        with torch.no_grad():
            a2 = net(x2, z2, m2).argmax(1, keepdim=True)  # double DQN: online net picks, target net values
            q2 = target(x2, z2, m2).gather(1, a2).squeeze(1)
            y = r + (1 - done) * a.gamma ** dt * q2
        q = net(x, z, torch.ones_like(m2)).gather(1, act[:, None]).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(q, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        opt.step()
        with torch.no_grad():
            for p, pt in zip(net.parameters(), target.parameters()):
                pt.mul_(1 - a.tau).add_(p, alpha=a.tau)
        return loss.item()

    for ep in range(a.days):
        t0 = time.time()
        agent.eps = a.eps[0] + (a.eps[1] - a.eps[0]) * min(1, ep / max(1, 0.7 * a.days))
        sim = FleetSim(train, int(rng.integers(len(train.dates))), agent, seed=a.seed * 100000 + ep)
        agent.begin(sim)
        losses = []
        while sim.t < 24 * 60:
            sim.step()
            if replay.size >= 20 * a.batch:
                losses += [learn() for _ in range(a.updates)]
        agent.on_off(sim, np.flatnonzero(agent.pend))  # the day ends: close the open transitions, as a cut
        s = sim.res.summary()
        row = {"day": ep, "date": str(sim.date.date()), "eps": agent.eps, "train_empty": s["empty_share"],
               "train_served": s["served_share"], "loss": np.mean(losses) if losses else np.nan,
               "replay": replay.size, "seconds": time.time() - t0}
        if (ep + 1) % a.eval_every == 0 or ep == a.days - 1:
            export(net, OUT / "dqn_last.npz")
            row["val_empty"], row["val_served"] = evaluate(pool, OUT / "dqn_last.npz", val_days)
            if row["val_empty"] < best:
                best = row["val_empty"]
                export(net, OUT / "dqn_best.npz")
            torch.save(net.state_dict(), OUT / "dqn_last.pt")
        log.append(row)
        pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    pool.shutdown()
    print(f"best validation empty share {best:.4f} -> {OUT / 'dqn_best.npz'}")


if __name__ == "__main__":
    main()
