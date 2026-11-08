# 07 — First results and what they do not yet show

This note summarises the first complete output of the project: a learned repositioning policy compared with the two baselines, and how that comparison changes when the assumptions change. It draws on [04-baseline](04-baseline.md), [05-simulator](05-simulator.md) and [06-policy](06-policy.md). The numbers come from `reports/sensitivity.csv` (written by `scripts/run_sensitivity.py`) and from `reports/figures/policy_sensitivity.png` (written by `scripts/plot_policy.py`).

## The question

Can a taxi that is idle earn more by moving between zones than by staying where its last passenger left it, and can a learned policy find better moves than a simple rule?

## What is compared

| Name | Rule |
|---|---|
| B1, highest-demand zone | Go to the zone with the most pickups at that weekday and hour, whatever the travel cost. |
| B2, stay put | Never move. |
| Q-learning policy | Learned table of values, one per weekday, hour and zone, for 9 actions: stay, or go to one of the 8 nearest zones. Trained on 2022-2024 only. |

All three are run in the same simulator, with the same rules, on 2022-2024 (train, in-sample) and on 2025-2026 (test, out of sample). The unit is net USD per taxi-hour: fares earned minus the cost of empty driving.

## Base case

Mean of 3 runs of 3,000 taxis for 24 hours.

| Parameters | B1 | B2 | Q-learning policy |
|---|---|---|---|
| Train (2022-2024, in-sample) | 36.7 | 35.9 | 54.4 |
| Test (2025-2026) | 39.8 | 51.1 | 59.4 |

On the test parameters the policy is about 16 % above the better baseline. The train figure is in-sample and is not used as evidence.

## Sensitivity

One assumption is changed at a time, and the policy is retrained each time (test parameters, net USD per taxi-hour).

| Assumption | Values tested | Policy | Best baseline | Gap |
|---|---|---|---|---|
| Trips per hour of a taxi that stays put (sets the calibration `alpha`) | 1.5 / **2** / 2.5 | 50.8 / **59.4** / 66.6 | 39.1 / **51.1** / 61.3 | +30 % / **+16 %** / +9 % |
| Empty-travel cost (USD per 100 km) | 4 / **8** / 16 | 59.5 / **59.4** / 59.2 | 51.1 / **51.1** / 51.1 | +16 % in all three |
| Neighbouring zones the policy can reach | 4 / **8** / 12 | 56.3 / **59.4** / 59.9 | 51.1 in all three | +10 % / **+16 %** / +17 % |
| Cap on pickups per hour for one taxi (a crude stand-in for competition) | 12 / 20 / **none** | 55.0 / 57.0 / **59.4** | 49.4 / 50.4 / **51.1** | +11 % / +13 % / **+16 %** |

Bold is the base case. In every setting the policy is ahead of both baselines on the test parameters. The cost of empty travel barely changes the policy, because it makes only short moves (about 0.15 USD per hour of empty-travel cost, see [06-policy](06-policy.md)). Higher costs mainly hurt B1.

## What the first output supports

- A learned policy that chooses when and where to move can earn more than staying put or going to the highest-demand zone, in this simulator, on data it did not see during training.
- The advantage holds across the four assumptions tested. Its size depends mostly on the trips-per-hour calibration, and less on the cost of travel.
- Most of the policy's moves are short trips in the early morning (about 3 h to 5 h), towards central Manhattan zones with high demand (see `reports/figures/policy_where_when.png`).

## What the first output does not show

The model is simplified. The main limits, in order of importance:

1. **One taxi at a time.** Each simulated taxi is alone in its zone, so it is never blocked by other taxis. If a whole fleet followed the policy, the destination zones would fill up and the gain would be smaller. The reported gains are therefore an **upper bound**. The cap on pickups per hour is a first, crude test of this effect; a proper fleet model is still needed.
2. **Calibration, not measurement.** The number of trips per hour for a taxi that stays put is a team assumption, and it sets the competition factor `alpha`. The size of the gain depends on it (+9 % to +30 % across the tested values). Absolute dollar figures are not predictions of real income.
3. **Empty-travel cost is a proxy.** The distance between two zones comes from loaded trips (see [04-baseline](04-baseline.md)), and the cost is 8 USD per 100 km, a team assumption. The cost is per kilometre only: it does not price the driver's time, although that time is partly counted through trips not taken.
4. **Mean durations and fares.** Trip durations and fares are averages by zone, weekday and hour. Their variance, which matters for the wait and the revenue, is ignored (see [05-simulator](05-simulator.md)).
5. **Only the 8 nearest zones (base case).** The policy cannot reach a distant zone in one decision. With 12 zones the result is almost the same, so this limit is not the main one.
6. **Table, not a model of demand.** The policy is a lookup table. It does not generalise to demand that changes after 2022-2024, except through the state the taxi is in.
7. **Discount chosen in-sample.** The discount factor `gamma_h = 0.70` was selected on the train parameters, which the policy was also trained on (see [06-policy](06-policy.md)).
8. **Unobserved demand.** Completed trips do not show riders who gave up or the demand that was not served. The simulator assumes that the pickups in the data are the whole demand.

## Reading the result

**Update:** note [09-fleet](09-fleet.md) tests the first limit above with 1,000 taxis that share the demand. The gain shrinks a lot and, with high demand per taxi, disappears on the 2025-2026 parameters. Read the conclusion below with that note.

The first output shows that the approach works in the simulator: the policy learns to move taxis when it pays, and it beats the two simple rules across the assumptions tested. It does not yet show how much a real fleet would earn. Before that claim can be made, the next step is a model where several taxis share the same zones, and where the competition effect is estimated rather than assumed.
