# 12 — Cross-validation by year, and the final comparison

Status: run of 2026-11-09 with the fleet of note 13 and an empty-travel cost of 0.125 USD/km. Figures: `reports/figures/cv_*.png`.

## Goal

A fleet of taxis that adapts to the other taxis: all of them share one policy that sees how crowded its zone is and learns to cut the share of the time without a client (note 11). This note checks that the result does not depend on one particular year, and compares the policy with the two baselines of the README.

## Method

- **Cross-validation by year, inside 2022-2024.** Three folds, each one leaves a year out: the policy learns in the city built from the two other years and is run in the city of the held-out year. The demand, fares, trip destinations and durations of the city come only from the years of that role. Years are not shuffled, so each fold is one real year.
- **Final test.** The policy learns on all of 2022-2024 and is run once on 2025-2026. Nothing was chosen on that period in this run.
- **Fleet.** Taxis on duty by weekday and hour, from the TLC monthly report (note 13). Learned with the profile of the training years, run with the profile of the held-out year.
- **Empty-travel cost.** 0.125 USD/km (12.5 USD per 100 km): the middle of the 0.10 to 0.15 USD/km fuel price checked for New York. It does not enter the empty-time reward, so it only changes the net income shown.
- **Policies.** Learned policy (objective: hours with a client, 40 training weeks, 5 % random actions at evaluation); B1, the zone with the most trips at this weekday and hour in the training years; B2, stay put.
- **Measures.** Share of the time without a client (empty time, driving plus waiting), share of the observed pickups served, net USD per taxi-hour on duty. Mean of 3 runs per policy and fold.
- All the parameters are listed in `docs/parameters/README.md`.

## Results

| Fold | Taxis on duty (mean / peak) | Empty share: B2 stay put | B1 | **Learned policy** | Served: B2 / learned | Net USD/h: B2 / learned |
|---|---|---|---|---|---|---|
| val 2022 | 2,235 / 4,216 | 0.759 | 0.951 | **0.701** | 0.56 / 0.69 | 14.3 / 17.2 |
| val 2023 | 2,427 / 4,693 | 0.767 | 0.953 | **0.716** | 0.59 / 0.70 | 17.6 / 21.1 |
| val 2024 | 2,699 / 5,384 | 0.746 | 0.955 | **0.713** | 0.63 / 0.71 | 18.7 / 21.0 |
| test 2025-2026 | 3,081 / 5,922 | 0.709 | 0.962 | **0.699** | 0.67 / 0.70 | 21.3 / 22.0 |

B1 serves 6 % of the pickups and earns 2.3 to 3.3 USD/h in every fold.

- **The learned policy is first in every fold, but the gap with staying put is small and shrinks:** 5.8, 5.1, 3.3 and 1.0 points of empty share. On the test it is 0.699 against 0.709, which is probably within the spread between runs (not measured here). The better measure on the test is the share served (0.70 against 0.67).
- **By hour (test), the learned policy is better than staying put at night and in the evening** (for example 0.72 against 0.81 at 0 h, 0.67 against 0.75 at 21 h) **and worse between about 6 h and 16 h** (0.66 against 0.62 at 12 h and 15 h).
- **B1 is the worst:** all the taxis go to the same few zones. It says little about what a driver would do.
- An earlier run with a constant fleet of about 3,500 taxis and a cost of 8 USD per 100 km gave 0.73 to 0.79 for the learned policy against 0.84 to 0.95 for B2. That gap was due to a fleet too large for B2, so those numbers are replaced by the table above.

## Limits

1. **Parameters were fixed before the cross-validation**, partly after looking at results on 2022-2024 and on 2025-2026 (note 11: the 5 % random rate, the crowd bins). The folds therefore do not give a fully clean estimate. They show that the gain is not tied to one year.
2. **The shape of the fleet over the day is an assumption** (note 13) and probably explains part of the behaviour by hour. It was not varied.
3. **The test mixes two changes**: a new year, and a fleet 25 % larger than the one the policy learned with. I did not separate them.
4. **One training run per fold.** The spread between folds mixes the year effect and the training randomness.
5. **Discount 0.70 per hour and the 8 nearest zones** are not re-estimated per fold. The zone-pair distances come from 2022-2024 loaded trips, also in the held-out year.
6. **Absolute levels depend on the simulator** (mean fares and durations, observed pickups taken as the whole demand, no traffic). Empty shares of 0.70 to 0.77 are simulator outputs; the TLC report gives about 0.50 for real taxis.
7. **The objective is empty time.** Income is reported but was not optimised in this run.
