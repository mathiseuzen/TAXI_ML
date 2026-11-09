# 12 — Cross-validation by year, and the final comparison

Status: one run (`scripts/run_cv.py`), figures `reports/figures/cv_*.png`.

## Goal

A fleet of taxis that adapts to the other taxis: all of them share one policy that sees how crowded its zone is and learns to cut the share of the time without a client (note 11). This note checks that the result does not depend on one particular year, and compares the policy with the two baselines of the README.

## Method

- **Cross-validation by year, inside 2022-2024.** Three folds, each one leaves a year out: the policy learns in the city built from the two other years and is run in the city of the held-out year. The demand, fares, trip destinations and durations of the city come only from the years of that role. Years are not shuffled, so each fold is one real year.
- **Final test.** The policy learns on all of 2022-2024 and is run once on 2025-2026. Nothing was chosen on that period in this run.
- **Empty-travel cost.** 0.125 USD/km (12.5 USD per 100 km), since 2026-11-09. The folds were run once at 8 USD per 100 km and again at 12.5; the empty and served shares did not change, the net income of B1 fell (for example 1.81 to 1.46 USD/h on test).
- **Fleet size.** 1.5 times the peak number of occupied taxis of the *training* years (3,304 to 3,601 taxis), the same number in the held-out year.
- **Policies.** Learned policy (objective: hours with a client, 40 training weeks, 5 % random actions at evaluation); B1, the zone with the most trips at this weekday and hour in the training years; B2, stay put.
- **Measures.** Share of the time without a client (empty time, driving plus waiting), share of the observed pickups served, net USD per taxi-hour. Mean of 3 runs per policy and fold.

## Results (empty time, lower is better)

| Fold | B2 stay put | B1 highest-demand zone | Learned policy |
|---|---|---|---|
| val 2022 | 0.953 | 0.977 | **0.784** |
| val 2023 | 0.949 | 0.974 | **0.786** |
| val 2024 | 0.911 | 0.970 | **0.752** |
| test 2025-2026 | 0.841 | 0.972 | **0.728** |

Share of the observed pickups served: learned 0.66 to 0.72, B2 0.15 to 0.36, B1 0.06. Net USD per taxi-hour: learned 11.8 to 19.1, B2 2.7 to 11.1, B1 1.0 to 2.1.

- The learned policy is first in every fold and in the test. The result is stable across the three validation years (0.75 to 0.79).
- By hour (test), the learned policy is no better than staying put between 4 h and 7 h, and it is clearly better from 10 h to 23 h.
- B1 is the worst: all the taxis go to the same few zones and almost all of them wait there with no client. It is a weak baseline in a fleet and says little about what a driver would do.

## Limits

1. **Parameters were fixed before the cross-validation**, partly after looking at results on 2022-2024 and on 2025-2026 (note 11: the 5 % random rate, the crowd bins, the fleet size). The folds therefore do not give a fully clean estimate. They show that the gain is not tied to one year.
2. **The fleet size is an assumption** (1.5 times the peak of occupied taxis). Note 11 shows the ranking holds at 1.0 and 2.0 times, but that was not repeated inside the folds.
3. **One training run per fold.** The spread between folds mixes the year effect and the training randomness.
4. **Empty-travel cost 12.5 USD per 100 km (0.125 USD/km, the middle of the 0.10 to 0.15 USD/km fuel price checked for New York) and discount 0.70 per hour** are not re-estimated per fold. The cost does not enter the empty-time reward, so it changes only the net income reported; the empty shares are identical to a first run at 8 USD per 100 km. The zone-pair distances come from 2022-2024 loaded trips, also in the held-out year.
5. **Absolute levels depend on the simulator** (mean fares and durations, 8 nearest zones, observed pickups taken as the whole demand). The 0.73 to 0.79 empty share is a simulator output, not a measure of real taxis.
6. **The objective is empty time.** Income is reported but was not optimised in this run.
