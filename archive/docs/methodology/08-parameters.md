# 08 — Parameters

This note lists every parameter that the results depend on: its value, where it is set in the code, how it was chosen, and which values were tested. It is the reference to check when a number in [06-policy](06-policy.md) or [07-first-results](07-first-results.md) needs explaining.

Each parameter has one of four origins:

- **Team assumption**: a choice made by the team, not measured. It can be changed.
- **Calibrated**: set so that the simulator matches a target (here, 2 trips per hour for a taxi that stays put). Not measured.
- **Chosen in-sample**: picked by comparing results on the training period. Its value is optimistic, because the same data was used to choose and to judge.
- **Fixed by the data or the platform**: a unit or a rule taken from the data (for example, TLC distances are in miles).

## Economic parameters

| Parameter | Base value | Code | Origin | Tested values | Meaning |
|---|---|---|---|---|---|
| Empty-travel cost | **12.5 USD per 100 km (0.125 USD/km) since 2026-11-09**; 8 USD per 100 km (0.08) before | `COST_PER_KM` in `scripts/simulator.py` | Team check: fuel costs 0.10 to 0.15 USD per km in New York, middle taken | 4, 8, 16 (one taxi, at 8 as base) | Cost of driving without a passenger. Applied to the distance between the current and the target zone. The results of notes 04 to 11 were computed at 8 USD per 100 km and were not rerun; note 12 uses 12.5. |
| Distance unit conversion | 1.609344 km per mile | `scripts/simulator.py` | Fixed by the data | none | TLC `trip_distance` is in miles. Without this conversion the cost would be understated by about 40 %. |
| Inter-zone distance | Average loaded-trip distance, 2022-2024 | `data/processed/zone_pair_distance.parquet` | Proxy | none | Stands in for the empty-drive distance, which is not observed. See [04-baseline](04-baseline.md). |
| Fare | Average fare of the zone at that hour and weekday | `scripts/simulator.py` | Fixed by the data | none | Income earned on a trip. Variability is ignored. |
| Trip duration | Average duration between two zones at that hour | `data/processed/yellow_transitions.parquet` | Fixed by the data | none | Time spent on a trip or an empty drive. Variability is ignored. |

## Simulator parameters

| Parameter | Base value | Code | Origin | Tested values | Meaning |
|---|---|---|---|---|---|
| Trips per hour, taxi that stays put | 2 | `run_sensitivity.py` (`trips_target`) | Team assumption | 1.5, 2, 2.5 | Target used to calibrate α. The main source of uncertainty. |
| Competition factor α | 1.218 (train parameters) | `calibrate_alpha` in `scripts/simulator.py` | Calibrated | none, recalibrated for each target and cap | Converts zone pickups into the rate one taxi gets clients. Above 1, so it is a calibration coefficient, not a market share. See [05-simulator](05-simulator.md). |
| Reachable zones (K) | 8 nearest | `env.NEIGH` | Team assumption | 4, 8, 12 | How far the policy can send a taxi in one decision. Baselines are not limited by it. |
| Cap on pickups per hour per taxi | none | `lambda_cap` | Crude stand-in for competition | 12, 20, none | Upper bound on the clients one taxi can get in a zone per hour. |
| Simulated taxis per run | 3,000 | `N_TAXIS` in `scripts/run_policy.py` | Simulation setting | none | Taxis simulated in parallel. Results are averages over them. |
| Episode length | 24 hours | `scripts/simulator.py` | Simulation setting | none | One simulated day, from a random weekday, hour and zone. |
| Evaluation seeds | 1, 2, 3 | `EVAL_SEEDS` in `scripts/run_policy.py` | Simulation setting | none | Three runs with different random draws; results are their mean. |

## Policy parameters

| Parameter | Base value | Code | Origin | Tested values | Meaning |
|---|---|---|---|---|---|
| Discount per hour γ | 0.70 | `GAMMAS` in `scripts/run_policy.py` | Chosen in-sample | 0.70, 0.80, 0.90, 0.95 | How much the policy values future income. 0.70 means it looks about three hours ahead. |
| Training taxis | 20,000, in parallel | `scripts/policy.py` | Training setting | none | Taxis that learn at the same time, each from a random start. |
| Decisions per training taxi | 6,000 | `STEPS` in `scripts/run_policy.py` | Training setting | none | Number of decisions each training taxi makes. |
| Exploration rate | 0.30 falling to 0.05 | `scripts/policy.py` | Training setting | none | Probability of a random action during training, to try options not yet known to be good. |
| Learning rate | max(0.02, visits^-0.6) | `scripts/policy.py` | Training setting | none | How much one new observation changes a value. Falls as a state is visited more. |

## Data split

| Split | Years | Used for |
|---|---|---|
| Train | 2022-2024 | Fares, demand, flows, durations, distances, learning, choice of γ. |
| Test | 2025-2026 | Evaluation only. Never used to choose anything. |

## What is not a parameter but is still an assumption

- **Pickups in the data are the whole demand.** Riders who gave up are not observed.
- **One taxi at a time.** Taxis do not affect each other, except through the cap. This is the main reason the gains are an upper bound.
- **Mean durations and fares.** Their variability is ignored.

## Reading a number from the results

When a result is reported, the note should say which parameters it depends on. For example, "+16 % over the best baseline" holds for the base case (2 trips per hour, 8 USD per 100 km, 8 zones, no cap), and changes to +9 % to +30 % with the trips-per-hour setting alone (see [07-first-results](07-first-results.md)).
