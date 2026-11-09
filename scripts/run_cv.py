"""Cross-validation by year of the fleet policy that cuts empty time, against the two baselines.

Usage: python scripts/run_cv.py   (after scripts/build_transitions.py and scripts/run_policy.py)
Folds: leave one year out inside 2022-2024. The policy learns in the city of the two other years and is run in the city
of the held-out year. B1 (zone with the most trips at this weekday and hour) is also computed on the two training years.
Last row group "test": learned on all of 2022-2024, run on 2025-2026, nothing chosen on it.
Fleet size = FLEET_X times the peak number of occupied taxis of the training years (note 11), same size in validation.
Writes reports/cv_summary.csv (one row per fold and policy) and reports/cv_by_hour.csv (empty share per hour).
"""
from pathlib import Path

import pandas as pd

import fleet
import simulator as sim

REPORTS = Path(__file__).resolve().parent.parent / "reports"
YEARS = (2022, 2023, 2024)
FLEET_X, EPISODES, N_SEEDS, EVAL_EPS = 1.5, 40, 3, 0.05
LEARNED, B1, B2 = "Learned policy", "B1 highest-demand zone", "B2 stay put"


def main() -> None:
    gamma = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]
    folds = [(f"val {y}", [t for t in YEARS if t != y], sim.Env("train", [y])) for y in YEARS]
    folds.append(("test 2025-2026", list(YEARS), sim.Env("test")))
    rows, by_hour = [], []
    for name, train_years, env_val in folds:
        env_tr = sim.Env("train", train_years)
        n = round(FLEET_X * fleet.peak_occupied(env_tr))
        print(f"{name}: learn on {train_years}, {n} taxis", flush=True)
        L, _ = fleet.train_live(env_tr, gamma, n, EPISODES, objective="busy_time", log=lambda m: None)
        policies = {B2: sim.stay, B1: sim.highest_demand(sim.best_zones(env_tr)),
                    LEARNED: fleet.Live(env_tr, gamma, learn=False, eps=EVAL_EPS, Q=L.Q, objective="busy_time")}
        for pname, p in policies.items():
            r = fleet.run(env_val, p, 1.0, N_SEEDS, n, seed0=50000)
            rows.append({"fold": name, "n_taxis": n, "policy": pname, "empty_share": 1 - r["busy_share"].mean(),
                         "drive_share": r["drive_share"].mean(), "served_share": fleet.served_share(env_val, r, n),
                         "net_per_hour": r["net_per_hour"].mean(), "trips_per_hour": r["trips_per_hour"].mean()})
            by_hour += [{"fold": name, "policy": pname, "hour": h, "empty_share": 1 - r["busy_share"][h]} for h in range(24)]
            print(f"  {pname}: empty {rows[-1]['empty_share']:.3f}, served {rows[-1]['served_share']:.3f}, "
                  f"net {rows[-1]['net_per_hour']:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(REPORTS / "cv_summary.csv", index=False)
        pd.DataFrame(by_hour).to_csv(REPORTS / "cv_by_hour.csv", index=False)


if __name__ == "__main__":
    main()
