"""Fleet that cuts empty time: train with the empty-time objective and compare it with the income objective.

Usage: python scripts/run_fleet_empty.py   (after scripts/run_policy.py)
Objective of the shared policy: hours with a client (so empty time, waiting plus empty driving, is the rest). The fleet
size is fixed for every policy, as a multiple of the peak number of occupied taxis on 2022-2024 (see note 11). The
service level is reported next to the empty time: share of the observed pickups served.
Writes reports/fleet_empty_summary.csv; for the base size only reports/fleet_empty_training.csv and
data/processed/fleet_empty_stats.npz (decisions by state and moves by zone pair, used by plot_fleet_empty.py).
A size already in the summary is skipped.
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
OBJECTIVES = {"income": "Live, income", "busy_time": "Live, empty time"}


def main() -> None:
    out = REPORTS / "fleet_empty_summary.csv"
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
        learned, history = {}, []
        for obj in OBJECTIVES:
            L, h = fleet.train_live(env["train"], gamma, n, EPISODES, objective=obj, log=lambda m: None)
            learned[obj] = L.Q
            history += [{"objective": obj, **row} for row in h]
            print(f"  trained {obj}: empty share {h[-1]['empty_share']:.3f}", flush=True)
        live = {  # greedy versions record their decisions for the graphs
            name: fleet.Live(env["train"], gamma, learn=False, Q=learned[obj], objective=obj, record=True)
            for obj, name in OBJECTIVES.items()
        }
        policies = {
            "B2 stay put": sim.stay,
            "Local greedy (sees the crowd)": fleet.LocalGreedy(),
            "Policy learned for one taxi": pol.q_policy(Q_single),
            **{f"{name} (greedy)": p for name, p in live.items()},
            **{f"{name} (5 % random)": fleet.Live(env["train"], gamma, learn=False, eps=0.05, Q=learned[obj])
               for obj, name in OBJECTIVES.items()},
        }
        rows, stats = [], {}
        for split in env:
            for name, p in policies.items():
                if isinstance(p, fleet.Live) and p.record:
                    p.stat[:], p.flows[:] = 0, 0
                r = fleet.run(env[split], p, 1.0, N_SEEDS, n, seed0=50000)
                if isinstance(p, fleet.Live) and p.record:
                    stats[f"stat|{name}|{split}"], stats[f"flows|{name}|{split}"] = p.stat.copy(), p.flows.copy()
                rows.append({"size": size, "n_taxis": n, "split": split, "policy": name,
                             "empty_share": 1 - r["busy_share"].mean(), "drive_share": r["drive_share"].mean(),
                             "served_share": fleet.served_share(env[split], r, n),
                             "trips_per_hour": r["trips_per_hour"].mean(), "net_per_hour": r["net_per_hour"].mean()})
                print(f"  {split} {name}: empty {rows[-1]['empty_share']:.3f}, driving {rows[-1]['drive_share']:.3f}, "
                      f"served {rows[-1]['served_share']:.3f}", flush=True)
        if size == SIZES[0]:
            pd.DataFrame(history).to_csv(REPORTS / "fleet_empty_training.csv", index=False)
            np.savez(PROCESSED / "fleet_empty_stats.npz", n_seeds=N_SEEDS, **stats)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        done = pd.read_csv(out)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
