"""How much do the results depend on the assumptions? Retrain and compare for each setting, one at a time.

Usage: python scripts/run_sensitivity.py   (after scripts/run_policy.py, which chooses gamma_h)
Writes reports/sensitivity.csv: net income per hour of the two baselines and the policy, on train and test parameters.

Settings (the base case is the middle value of each group):
- trips per hour of a taxi that stays put, used to calibrate alpha: 1.5, 2, 2.5
- empty-travel cost per 100 km: 4, 8, 16 USD
- number of neighbouring zones the policy can go to: 4, 8, 12
- cap on the pickups per hour one taxi can get in a zone (a crude stand-in for competition): 12, 20, none
"""
from pathlib import Path

import pandas as pd

import policy as pol
import simulator as sim
from run_policy import STEPS, evaluate

REPORTS = Path(__file__).resolve().parent.parent / "reports"
BASE = {"trips_target": 2.0, "cost_per_100km": 8.0, "neighbors": 8, "lambda_cap": float("inf")}
GROUPS = {
    "trips_target": (1.5, 2.0, 2.5),
    "cost_per_100km": (4.0, 8.0, 16.0),
    "neighbors": (4, 8, 12),
    "lambda_cap": (12.0, 20.0, float("inf")),
}


def main() -> None:
    gamma = pd.read_csv(REPORTS / "policy_tuning.csv").sort_values("net_train").iloc[-1]["gamma_h"]
    env = {s: sim.Env(s) for s in ("train", "test")}
    best = sim.best_zones(env["train"])
    alphas = {}  # alpha depends on the target and on the cap
    done, rows = {}, []

    for group, values in GROUPS.items():
        for value in values:
            setting = {**BASE, group: value}
            key = tuple(setting.values())
            if key not in done:
                target, cap = setting["trips_target"], setting["lambda_cap"]
                if (target, cap) not in alphas:
                    alphas[(target, cap)] = sim.calibrate_alpha(
                        env["train"].variant(lambda_cap=cap), target=target, n_taxis=3000, horizon_h=24, seed=0)
                alpha = alphas[(target, cap)]
                e = {s: env[s].variant(cost_per_km=setting["cost_per_100km"] / 100, k=int(setting["neighbors"]),
                                       lambda_cap=cap)
                     for s in env}
                Q, _ = pol.train_q(e["train"], alpha, gamma_h=gamma, steps=STEPS)
                policies = {
                    "B1 highest-demand zone": sim.highest_demand(best),
                    "B2 stay put": sim.stay,
                    "Q-learning policy": pol.q_policy(Q),
                }
                done[key] = [
                    {"split": split, "policy": name, "alpha": alpha,
                     **{k: v.mean() for k, v in evaluate(e[split], p, alpha).items()}}
                    for split in e for name, p in policies.items()
                ]
                print(f"{setting}: " + ", ".join(
                    f"{r['policy'][:2]} {r['split']} {r['net_per_hour']:.1f}" for r in done[key]), flush=True)
            rows += [{"group": group, "value": value, **r} for r in done[key]]

    pd.DataFrame(rows).to_csv(REPORTS / "sensitivity.csv", index=False)
    print(f"Written: {REPORTS / 'sensitivity.csv'}")


if __name__ == "__main__":
    main()
