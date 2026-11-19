"""Tune, train and evaluate the Q-learning policy against the two baselines.

Usage: python scripts/run_policy.py
Needs data/processed/yellow_transitions.parquet (python scripts/build_transitions.py).
Writes reports/policy_tuning.csv, reports/policy_by_hour.csv, reports/policy_recommendations.csv
and data/processed/policy_q.npz.

Everything is learned on the train parameters (2022-2024). The discount gamma_h is chosen by income on the train
parameters, which is in-sample; the test parameters (2025-2026) are never used to choose anything.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import policy as pol
import simulator as sim

REPORTS = Path(__file__).resolve().parent.parent / "reports"
GAMMAS = (0.70, 0.80, 0.90, 0.95)  # discount per hour tried
STEPS = 6000  # decision epochs per taxi during training (20,000 taxis in parallel)
N_TAXIS, EVAL_SEEDS = 3000, (1, 2, 3)  # evaluation: 3 runs of 3,000 taxis, 24 hours each


def evaluate(env, policy, alpha):
    runs = [sim.simulate(env, policy, alpha, n_taxis=N_TAXIS, horizon_h=24, seed=s) for s in EVAL_SEEDS]
    return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}


def recommendations(Q, visits, env_train, env_test):
    """One row per (weekday, hour, zone): what the policy does there, and how often the state was seen in training."""
    w, h, z = np.meshgrid(np.arange(7), np.arange(24), np.arange(env_train.nz), indexing="ij")
    a = Q.argmax(axis=3)
    target = np.where(a == 0, z, env_train.NEIGH[z, np.maximum(a - 1, 0)])
    slot_total = env_test.R.sum(axis=2, keepdims=True)
    return pd.DataFrame(
        {
            "weekday": w.ravel(),
            "hour": h.ravel(),
            "zone": env_train.zones[z.ravel()],
            "target_zone": env_train.zones[target.ravel()],
            "move": (a > 0).ravel(),
            "q_stay": Q[..., 0].ravel(),
            "q_best": Q.max(axis=3).ravel(),
            "weight_test": (env_test.R / slot_total).ravel(),  # share of the slot's pickups in 2025-2026
            "seen": (visits.sum(axis=3) > 0).ravel(),
        }
    )


def main() -> None:
    env = {s: sim.Env(s) for s in ("train", "test")}
    alpha = sim.calibrate_alpha(env["train"], n_taxis=3000, horizon_h=24, seed=0)
    print(f"alpha = {alpha:.4f}")

    tuning, best = [], None
    for g in GAMMAS:
        Q, visits = pol.train_q(env["train"], alpha, gamma_h=g, steps=STEPS)
        net = evaluate(env["train"], pol.q_policy(Q), alpha)["net_per_hour"].mean()
        tuning.append({"gamma_h": g, "steps": STEPS, "net_train": net})
        print(f"gamma_h {g}: net on train parameters {net:.2f} USD/h")
        if best is None or net > best[0]:
            best = (net, g, Q, visits)
    _, gamma, Q, visits = best
    pd.DataFrame(tuning).to_csv(REPORTS / "policy_tuning.csv", index=False)
    print(f"Chosen gamma_h: {gamma}")

    policies = {
        "B1 highest-demand zone": sim.highest_demand(sim.best_zones(env["train"])),
        "B2 stay put": sim.stay,
        "Q-learning policy": pol.q_policy(Q),
    }
    rows = []
    print(f"\n{'split':6} {'policy':24} {'net USD/h':>10} {'trips/h':>8} {'empty cost USD/h':>17}")
    for split, e in env.items():
        for name, p in policies.items():
            r = evaluate(e, p, alpha)
            print(f"{split:6} {name:24} {r['net_per_hour'].mean():10.2f} {r['trips_per_hour'].mean():8.2f} "
                  f"{r['cost_per_hour'].mean():17.3f}")
            rows += [{"split": split, "policy": name, "hour": h, **{k: v[h] for k, v in r.items()}} for h in range(24)]
    pd.DataFrame(rows).to_csv(REPORTS / "policy_by_hour.csv", index=False)

    rec = recommendations(Q, visits, env["train"], env["test"])
    rec.to_csv(REPORTS / "policy_recommendations.csv", index=False)
    pol.save(Q, env["train"])
    moved = np.average(rec["move"], weights=rec["weight_test"])
    print(f"\nShare of taxis (weighted by test pickups) that the policy sends elsewhere: {moved:.1%}")
    print(f"Written: {REPORTS / 'policy_by_hour.csv'}, policy_recommendations.csv, policy_tuning.csv, {pol.Q_FILE}")


if __name__ == "__main__":
    main()
