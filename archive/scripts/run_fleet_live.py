"""Fleet where the taxis see the crowd around them and learn together. Rules: docs/methodology/11-live-fleet.md.

Usage: python scripts/run_fleet_live.py   (after scripts/run_policy.py)
Demand is the observed pickups (scale 1): nothing is calibrated to a number of trips per hour. The one free quantity is
the fleet size, given as a multiple of the peak number of occupied taxis (train parameters) and kept the same on test.
Writes reports/fleet_live_summary.csv (one row per size, split and policy), and for the base size only
reports/fleet_live_training.csv and reports/fleet_live_by_hour.csv. A size already in the summary is skipped.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fleet
import policy as pol
import simulator as sim

REPORTS = Path(__file__).resolve().parent.parent / "reports"
PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
SIZES = (1.5, 1.0, 2.0)  # fleet size / peak occupied taxis; base first
EPISODES, N_SEEDS = 40, 3


def main() -> None:
    out = REPORTS / "fleet_live_summary.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["size"])
    gamma = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]
    env = {s: sim.Env(s) for s in ("train", "test")}
    Q_single = pol.load()[0]
    peak = fleet.peak_occupied(env["train"])

    for size in SIZES:
        if (done["size"] == size).any():
            continue
        n = round(size * peak)
        print(f"size {size} x peak {peak:.0f} = {n} taxis", flush=True)
        L, history = fleet.train_live(env["train"], gamma, n, EPISODES)
        policies = {
            "B2 stay put": sim.stay,
            "Local greedy (sees the crowd)": fleet.LocalGreedy(),
            "Policy learned for one taxi": pol.q_policy(Q_single),
            "Live fleet policy (greedy)": fleet.Live(env["train"], gamma, learn=False, Q=L.Q),
            "Live fleet policy (5 % random)": fleet.Live(env["train"], gamma, learn=False, eps=0.05, Q=L.Q),
        }
        rows, by_hour = [], []
        for split in env:
            for name, p in policies.items():
                r = fleet.run(env[split], p, 1.0, N_SEEDS, n, seed0=50000)
                rows.append({"size": size, "n_taxis": n, "split": split, "policy": name,
                             "net_per_hour": r["net_per_hour"].mean(), "net_sd": r["net_sd"],
                             "trips_per_hour": r["trips_per_hour"].mean(), "cost_per_hour": r["cost_per_hour"].mean()})
                by_hour += [{"split": split, "policy": name, "hour": h, "net_per_hour": r["net_per_hour"][h],
                             "trips_per_hour": r["trips_per_hour"][h]} for h in range(24)]
                print(f"  {split} {name}: net {rows[-1]['net_per_hour']:.2f} (sd {r['net_sd']:.2f}), "
                      f"trips {rows[-1]['trips_per_hour']:.2f}", flush=True)
        if size == SIZES[0]:
            pd.DataFrame(history).to_csv(REPORTS / "fleet_live_training.csv", index=False)
            pd.DataFrame(by_hour).to_csv(REPORTS / "fleet_live_by_hour.csv", index=False)
            np.savez(PROCESSED / "fleet_live_q.npz", Q=L.Q, zones=env["train"].zones, neigh=env["train"].NEIGH)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        done = pd.read_csv(out)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
