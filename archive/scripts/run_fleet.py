"""Fleet of taxis that share the demand: learn the equilibrium policy and compare it with the baselines.

Usage: python scripts/run_fleet.py   (after scripts/run_policy.py, which chooses gamma_h and writes the one-taxi policy)
Writes reports/fleet_summary.csv (one row per target, split and policy), and for the base target only
reports/fleet_by_hour.csv, reports/fleet_occupancy.csv, reports/fleet_training.csv and data/processed/fleet_policy_q.npz.

For each target (trips per hour of a fleet that never moves, which sets the demand scale) the equilibrium policy is
learned on the train parameters (2022-2024) and everything is evaluated on train and on test (2025-2026). A target
already in fleet_summary.csv is skipped, so a stopped run can be restarted.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fleet
import policy as pol
import simulator as sim

REPORTS = Path(__file__).resolve().parent.parent / "reports"
PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
BASE_TARGET = 2.0
TARGETS = (BASE_TARGET, 1.0, 1.5, 2.5)  # base first, so its details exist early
N_TAXIS, N_SEEDS = 1000, 5


def main() -> None:
    summary_file = REPORTS / "fleet_summary.csv"
    summary = pd.read_csv(summary_file) if summary_file.exists() else pd.DataFrame(columns=["target"])
    gamma = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]
    env = {s: sim.Env(s) for s in ("train", "test")}
    best = sim.best_zones(env["train"])
    Q_single = pol.load()[0]  # learned alone, without the others (note 06)

    for target in TARGETS:
        if (summary["target"] == target).any():
            continue
        scale = fleet.calibrate_scale(env["train"], target, N_TAXIS)
        print(f"target {target}: scale {scale:.2f}", flush=True)
        Q, history = fleet.train_equilibrium(env["train"], scale, gamma, n_taxis=N_TAXIS)
        policies = {
            "B1 highest-demand zone": sim.highest_demand(best),
            "B2 stay put": sim.stay,
            "Policy learned for one taxi": pol.q_policy(Q_single),
            "Fleet policy (greedy)": pol.q_policy(Q),
            "Fleet policy (equilibrium)": fleet.softmax_policy(Q, seed=7),
        }
        rows, by_hour, occupancy = [], [], {}
        for split in env:
            for name, p in policies.items():
                r = fleet.run(env[split], p, scale, N_SEEDS, N_TAXIS, seed0=50000)
                rows.append({"target": target, "scale": scale, "split": split, "policy": name,
                             "net_per_hour": r["net_per_hour"].mean(), "net_sd": r["net_sd"],
                             "trips_per_hour": r["trips_per_hour"].mean(), "cost_per_hour": r["cost_per_hour"].mean()})
                by_hour += [{"split": split, "policy": name, "hour": h, "net_per_hour": r["net_per_hour"][h],
                             "trips_per_hour": r["trips_per_hour"][h], "cost_per_hour": r["cost_per_hour"][h]}
                            for h in range(24)]
                occupancy[(split, name)] = r["occupancy"].sum(axis=(0, 1))
                print(f"  {split} {name}: net {rows[-1]['net_per_hour']:.2f} (sd {r['net_sd']:.2f}), "
                      f"trips {rows[-1]['trips_per_hour']:.2f}", flush=True)

        if target == BASE_TARGET:
            pd.DataFrame(history).to_csv(REPORTS / "fleet_training.csv", index=False)
            pd.DataFrame(by_hour).to_csv(REPORTS / "fleet_by_hour.csv", index=False)
            demand = env["test"].R.sum(axis=(0, 1))
            occ = pd.DataFrame({"zone": env["test"].zones, "demand_share": demand / demand.sum()})
            for name in policies:
                o = occupancy[("test", name)]
                occ[name] = o / o.sum()  # share of the idle taxi-steps spent in each zone
            occ.to_csv(REPORTS / "fleet_occupancy.csv", index=False)
            np.savez(PROCESSED / "fleet_policy_q.npz", Q=Q, zones=env["train"].zones, neigh=env["train"].NEIGH)

        pd.DataFrame(rows).to_csv(summary_file, mode="a", header=not summary_file.exists(), index=False)
        summary = pd.read_csv(summary_file)

    print(f"Written: {summary_file}")


if __name__ == "__main__":
    main()
