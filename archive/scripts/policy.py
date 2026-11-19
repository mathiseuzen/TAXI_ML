"""Tabular Q-learning policy for the zone-level simulator. Rules and choices: docs/methodology/06-policy.md.

State: (weekday, hour, zone). Actions: 0 = stay, 1..k = go to the k-th nearest zone. Reward of a decision: fares earned
minus the cost of the empty drive. Value of the next state is discounted by gamma_h per hour of elapsed time.
Many taxis learn in parallel; each batch updates every visited (state, action) once, with the mean of its targets.
"""
from pathlib import Path

import numpy as np

import simulator as sim

Q_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "policy_q.npz"
LR_MIN = 0.02


def targets(env, z):
    """Zone index of each action for taxis in zones z: column 0 is staying, the others are the nearest zones."""
    return np.concatenate([z[:, None], env.NEIGH[z]], axis=1)


def q_policy(Q):
    """Greedy policy: in each state, the action with the highest Q (ties, for example unseen states, mean stay)."""

    def policy(env, z, w, h):
        a = Q[w, h, z].argmax(axis=1)
        return targets(env, z)[np.arange(z.size), a]

    return policy


def train_q(env, alpha, gamma_h=0.95, n_taxis=20000, steps=1500, eps=(0.3, 0.05), seed=1234, Q0=None, visits0=0):
    """Learn Q on the simulator. eps goes linearly from eps[0] to eps[1] (share of random actions).

    Q0 starts from an earlier table (warm start), and visits0 is the visit count it is given, which sets how fast the
    learning rate falls (a higher count means smaller first updates).
    """
    rng = np.random.default_rng(seed)
    nz, n_actions = env.nz, 1 + env.k
    Q = np.zeros((7, 24, nz, n_actions), dtype=np.float32) if Q0 is None else Q0.copy()
    visits = np.full(Q.size, visits0, dtype=np.float32)
    Qf = Q.reshape(-1)  # flat view: updates below write into Q

    tau = rng.integers(0, 7 * 24, n_taxis).astype(float)
    share = env.R[(tau // 24).astype(int) % 7, (tau % 24).astype(int)].cumsum(axis=1)
    z = np.minimum((share < (rng.random(n_taxis) * share[:, -1])[:, None]).sum(axis=1), nz - 1)

    for step in range(steps):
        e = eps[0] + (eps[1] - eps[0]) * step / max(steps - 1, 1)
        w, h = (tau // 24).astype(int) % 7, (tau % 24).astype(int)
        a = Q[w, h, z].argmax(axis=1)
        a = np.where(rng.random(n_taxis) < e, rng.integers(0, n_actions, n_taxis), a)
        x = targets(env, z)[np.arange(n_taxis), a]

        r = sim.step_epoch(env, alpha, rng, tau, z, x)
        w2, h2 = (r["tau"] // 24).astype(int) % 7, (r["tau"] % 24).astype(int)
        target = (r["revenue"] - r["cost"]) + gamma_h ** (r["tau"] - tau) * Q[w2, h2, r["z"]].max(axis=1)

        flat = ((w * 24 + h) * nz + z) * n_actions + a
        sums = np.bincount(flat, weights=target, minlength=Q.size)
        counts = np.bincount(flat, minlength=Q.size)
        seen = counts > 0
        visits[seen] += counts[seen]
        lr = np.maximum(LR_MIN, visits[seen] ** -0.6)
        Qf[seen] += lr * (sums[seen] / counts[seen] - Qf[seen])
        z, tau = r["z"], r["tau"]
    return Q, visits.reshape(Q.shape)


def save(Q, env, path=Q_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, Q=Q, zones=env.zones, neigh=env.NEIGH)


def load(path=Q_FILE):
    f = np.load(path)
    return f["Q"], f["zones"], f["neigh"]
