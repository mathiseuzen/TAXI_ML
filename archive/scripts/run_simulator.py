"""Replay the two baselines in the simulator, on the train and test parameters.

Usage: python scripts/run_simulator.py
Needs data/processed/yellow_transitions.parquet (python scripts/build_transitions.py).
Writes reports/simulator_baselines_by_hour.csv.
alpha is calibrated once on the train parameters so that a taxi that stays put makes 2 trips per hour,
then kept fixed for the test parameters. The B1 zone for each weekday and hour is chosen on train.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import simulator as sim

OUT = Path(__file__).resolve().parent.parent / "reports" / "simulator_baselines_by_hour.csv"
N_TAXIS, HORIZON_H, SEED = 3000, 24, 0


def main() -> None:
    env = {s: sim.Env(s) for s in ("train", "test")}
    for s, e in env.items():
        print(f"{s}: speed {e.speed_kmh:.1f} km/h, distances filled from durations {e.n_dist_filled}, "
              f"still missing {e.n_dist_missing}")

    alpha = sim.calibrate_alpha(env["train"], n_taxis=N_TAXIS, horizon_h=HORIZON_H, seed=SEED)
    print(f"alpha (share of a zone's pickups one taxi captures) = {alpha:.5f}")

    best = sim.best_zones(env["train"])
    policies = {"B1 highest-demand zone": sim.highest_demand(best), "B2 stay put": sim.stay}

    rows = []
    print(f"\n{'split':6} {'policy':24} {'net USD/h':>10} {'trips/h':>8} {'empty cost USD/h':>17}")
    for split, e in env.items():
        for name, pol in policies.items():
            r = sim.simulate(e, pol, alpha, n_taxis=N_TAXIS, horizon_h=HORIZON_H, seed=SEED)
            print(f"{split:6} {name:24} {r['net_per_hour'].mean():10.2f} {r['trips_per_hour'].mean():8.2f} "
                  f"{r['cost_per_hour'].mean():17.3f}")
            for h in range(24):
                rows.append({"split": split, "policy": name, "hour": h, **{k: v[h] for k, v in r.items()}})

    # Self-check: staying put costs nothing, and the calibration holds on train.
    stay_train = pd.DataFrame(rows).query("split == 'train' and policy == 'B2 stay put'")
    assert stay_train["cost_per_hour"].sum() == 0, "stay-put must have no empty cost"
    assert abs(stay_train["trips_per_hour"].mean() - sim.TRIPS_PER_HOUR_TARGET) < 0.1, "calibration drifted"

    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nWritten: {OUT}")


if __name__ == "__main__":
    main()
