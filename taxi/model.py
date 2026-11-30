"""The learned repositioning policy: one Q-network shared by every taxi of both fleets (Double DQN, dueling head).

Input: the features of taxi.policies.features (its zone and its 8 nearest zones) + a learned embedding of its zone.
Output: one value per action (stay, or one of the 8 zones); masked actions are never chosen.
Value = expected discounted empty hours to come (negative): the network learns to cut the fleet's empty time.

Torch is needed to train (taxi.train). The trained weights are exported to .npz and can be run in numpy alone
(NumpyPolicy), which is what the evaluation and the map use.
"""
import numpy as np

from .config import N_ZONES
from .policies import N_CAND, N_FEAT, N_PER, N_PER_V1, features

EMB, HID = 16, 256


def build_net():
    import torch
    from torch import nn

    class QNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(N_ZONES, EMB)
            self.body = nn.Sequential(nn.Linear(N_FEAT + EMB, HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU())
            self.v, self.a = nn.Linear(HID, 1), nn.Linear(HID, N_CAND)

        def forward(self, x, z, mask):
            h = self.body(torch.cat([x, self.emb(z)], 1))
            a = self.a(h)
            q = self.v(h) + a - a.mean(1, keepdim=True)
            return q.masked_fill(~mask, -1e9)

    return QNet()


def export(net, path):
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez(path, **sd)


class NumpyPolicy:
    """Greedy policy from exported weights, no torch needed. Several paths (a list, or names joined by '+') = an
    ensemble: the Q-values of the networks are averaged."""

    def __init__(self, path):
        paths = path if isinstance(path, (list, tuple)) else str(path).split("+")
        self.ws = [dict(np.load(p)) for p in paths]

    def q(self, x, z, mask):
        return np.mean([self._q(w, x, z, mask) for w in self.ws], 0)

    @staticmethod
    def _q(w, x, z, mask):
        if w["body.0.weight"].shape[1] != x.shape[1] + w["emb.weight"].shape[1]:  # run-1 model: fewer features
            n = x.shape[0]
            x = np.concatenate([x[:, :N_CAND * N_PER].reshape(n, N_CAND, N_PER)[:, :, :N_PER_V1].reshape(n, -1),
                                x[:, N_CAND * N_PER:]], 1)
        h = np.concatenate([x, w["emb.weight"][z]], 1)
        h = np.maximum(h @ w["body.0.weight"].T + w["body.0.bias"], 0)
        h = np.maximum(h @ w["body.2.weight"].T + w["body.2.bias"], 0)
        a = h @ w["a.weight"].T + w["a.bias"]
        q = h @ w["v.weight"].T + w["v.bias"] + a - a.mean(1, keepdims=True)
        return np.where(mask, q, -1e9)

    def __call__(self, sim, idx):
        x, z, mask = features(sim, idx)
        return self.q(x, z, mask).argmax(1)


def _self_check():
    """The numpy forward pass gives the same values as torch."""
    import torch
    import tempfile, os
    net = build_net()
    x, z = torch.randn(5, N_FEAT), torch.randint(0, N_ZONES, (5,))
    mask = torch.ones(5, N_CAND, dtype=torch.bool)
    mask[0, 3] = False
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "w.npz")
        export(net, p)
        qn = NumpyPolicy(p).q(x.numpy(), z.numpy(), mask.numpy())
        q2 = NumpyPolicy(f"{p}+{p}").q(x.numpy(), z.numpy(), mask.numpy())  # ensemble of one net twice = the net
    qt = net(x, z, mask).detach().numpy()
    assert np.allclose(qn, qt, atol=1e-4), np.abs(qn - qt).max()
    assert np.allclose(q2, qn)
    print("numpy and torch agree")


if __name__ == "__main__":
    _self_check()
