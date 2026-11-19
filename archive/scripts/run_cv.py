"""Cross-validation by year of the fleet policy that cuts empty time, against the two baselines.

Usage: python scripts/run_cv.py   (after scripts/build_transitions.py and scripts/run_policy.py)
Folds: leave one year out inside 2022-2024. The policy learns in the city of the two other years and is run in the city
of the held-out year. B1 (zone with the most trips at this weekday and hour) is also computed on the two training years.
Last row group "test": learned on all of 2022-2024, run on 2025-2026, nothing chosen on it.
Fleet = taxis on duty by (weekday, hour) and year, from the TLC monthly report (note 13): the policy learns with the
profile of the training years and is run with the profile of the held-out year.
Writes reports/cv_summary.csv (one row per fold and policy) and reports/cv_by_hour.csv (empty share per hour).
"""
from pathlib import Path

import pandas as pd

import fleet
import simulator as sim

REPORTS = Path(__file__).resolve().parent.parent / "reports"
YEARS = (2022, 2023, 2024)
EPISODES, N_SEEDS, EVAL_EPS = 40, 3, 0.05
LEARNED, B1, B2 = "Learned policy", "B1 highest-demand zone", "B2 stay put"


def main() -> None:
    gamma = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]
    folds = [(f"val {y}", [t for t in YEARS if t != y], sim.Env("train", [y])) for y in YEARS]
    folds.append(("test 2025-2026", list(YEARS), sim.Env("test")))
    rows, by_hour = [], []
    for name, train_years, env_val in folds:
        env_tr = sim.Env("train", train_years)
        n_tr, n_val = fleet.fleet_profile(env_tr), fleet.fleet_profile(env_val)
        print(f"{name}: learn on {train_years} ({n_tr.mean():.0f} taxis on duty on average, peak {n_tr.max():.0f}), "
              f"run with {n_val.mean():.0f} on average, peak {n_val.max():.0f}", flush=True)
        L, _ = fleet.train_live(env_tr, gamma, n_tr, EPISODES, objective="busy_time", log=lambda m: None)
        policies = {B2: sim.stay, B1: sim.highest_demand(sim.best_zones(env_tr)),
                    LEARNED: fleet.Live(env_tr, gamma, learn=False, eps=EVAL_EPS, Q=L.Q, objective="busy_time")}
        for pname, p in policies.items():
            r = fleet.run(env_val, p, 1.0, N_SEEDS, n_val, seed0=50000)
            rows.append({"fold": name, "taxis_mean": n_val.mean(), "taxis_peak": n_val.max(), "policy": pname, "empty_share": 1 - r["busy_share"].mean(),
                         "drive_share": r["drive_share"].mean(), "served_share": fleet.served_share(env_val, r),
                         "net_per_hour": r["net_per_hour"].mean(), "trips_per_hour": r["trips_per_hour"].mean()})
            by_hour += [{"fold": name, "policy": pname, "hour": h, "empty_share": 1 - r["busy_share"][h]} for h in range(24)]
            print(f"  {pname}: empty {rows[-1]['empty_share']:.3f}, served {rows[-1]['served_share']:.3f}, "
                  f"net {rows[-1]['net_per_hour']:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(REPORTS / "cv_summary.csv", index=False)
        pd.DataFrame(by_hour).to_csv(REPORTS / "cv_by_hour.csv", index=False)


if __name__ == "__main__":
    main()
