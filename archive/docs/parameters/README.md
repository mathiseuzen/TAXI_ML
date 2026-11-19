# Parameters of the project

**State on 2026-11-09.** This file lists every number the results depend on, whether it is fixed or can be changed, so that anyone can see what was assumed. It replaces nothing: note [08-parameters](../methodology/08-parameters.md) keeps the parameters of the one-taxi experiments. When a value changes, edit it here and add a line to the history at the end.

## How to read it

Each parameter has a **status**:

| Status | Meaning |
|---|---|
| **Data** | Taken from the data, not chosen. |
| **Assumption** | A choice of the team, not measured. It can be changed, and the result may depend on it. |
| **Calibrated** | Set so that the simulator matches a target. Not measured. |
| **Chosen on train** | Picked by comparing results on 2022-2024, the same data the model learns from. Optimistic. |
| **Setting** | A technical setting of the simulation or of the training. Not a claim about the world. |

The column **Tested?** says whether we checked that the conclusion holds when the value changes. **"Not yet" means the result could depend on it.**

**Final run** means the model of the final goal: a fleet that adapts to the other taxis, trained with cross-validation by year (notes [11](../methodology/11-live-fleet.md), [12](../methodology/12-cross-validation.md), [13](../methodology/13-fleet-size.md)). Parameters marked "older runs only" belong to the one-taxi and the equilibrium-fleet experiments (notes 05 to 09), which are kept but are not the final model.

---

## 1. Data and split

| Parameter | Value | Status | Where | Tested? |
|---|---|---|---|---|
| Taxis used | Yellow taxis only | Assumption | `scripts/build_aggregates.py` | No. Green taxis are downloaded but not used. |
| Period | January 2022 to September 2026 | Data | `scripts/download_data.py` | n/a |
| Training years | 2022, 2023, 2024 | Assumption | `TRAIN_YEARS` in `scripts/build_aggregates.py` | n/a |
| Test years | 2025, 2026 (never used to choose anything) | Assumption | same | n/a |
| Cross-validation | 3 folds, each one leaves a year out of 2022-2024 | Assumption | `scripts/run_cv.py` | n/a |
| Zones | 262 zones (the 265 TLC zones minus 1, 264, 265) | Data | `EXCLUDED_ZONES` in `scripts/build_aggregates.py` | n/a |
| Demand | The observed pickups are taken as the whole demand | Assumption | whole model | No. Riders who gave up are not observed. |

## 2. Cleaning rules (note [01](../methodology/01-data-cleaning.md))

| Parameter | Value | Status | Where |
|---|---|---|---|
| Pickup date outside the file's month | Row removed | Assumption | `scripts/build_aggregates.py` |
| Pickup zone 1, 264 or 265 | Row removed | Assumption | `EXCLUDED_ZONES` |
| Duration of zero or less | Row removed | Assumption | `scripts/build_aggregates.py` |
| Duration above 3 hours | Row kept, duration blanked | Assumption | `MAX_DURATION_S = 3 * 3600` |
| Distance of zero or less | Row kept, distance blanked | Assumption | `scripts/build_aggregates.py` |
| Fare of zero or less | Row kept, fare blanked | Assumption | `scripts/build_aggregates.py` |
| Dropoff in an excluded zone | Row kept, taxi stays where it is in the simulator | Assumption | `scripts/build_aggregates.py`, `scripts/simulator.py` |

## 3. Money

| Parameter | Value | Status | Where | Tested? |
|---|---|---|---|---|
| **Cost of driving empty** | **0.125 USD per km (12.5 USD per 100 km)** since 2026-11-09, 8 USD per 100 km before | Assumption, from a check of New York fuel prices: 0.10 to 0.15 USD per km, middle taken | `COST_PER_KM` in `scripts/simulator.py` | Partly. One taxi at 4, 8, 16 USD per 100 km: almost no effect. Not in the fleet. In the final run it does not enter the learning (the reward is time with a client) and only changes the net income shown. |
| Miles to kilometres | 1.609344 | Data | `KM_PER_MILE` | n/a |
| Fare of a trip | Mean fare of the pickup zone at that weekday and hour | Data | `scripts/simulator.py` | No. Variability is ignored. |
| Other costs (driver, maintenance, tolls, parking) | Not included | Assumption | n/a | No |

## 4. Fleet size (note [13](../methodology/13-fleet-size.md))

| Parameter | Value | Status | Where | Tested? |
|---|---|---|---|---|
| **Average number of taxis on the road** | From the TLC monthly report (vehicles per day × hours per day ÷ 24), mean of the months of the years used: about 2,200 in 2022, 2,430 in 2023, 2,700 in 2024, 3,130 in 2025 | Data | `fleet_profile` in `scripts/fleet.py`, file `data/raw/tlc_monthly_report.csv` | n/a |
| **Shape over the week** | Taxis on duty at each weekday and hour are proportional to the taxis carrying a client at that time | Assumption (the report has no hourly figures) | `fleet_profile` | **Not yet.** It makes the night fleet very small (about 100 to 350 taxis at 3-4 h) and the rush-hour fleet about 4,200 to 5,400. |
| Taxis going on and off duty | Only idle taxis go off duty; new ones start in a zone drawn from the pickups | Assumption | `simulate_fleet` in `scripts/fleet.py` | No |
| Fleet in the held-out year | Profile of that year, not of the training years | Assumption | `scripts/run_cv.py` | n/a |
| Older rule: fleet = 1.5 × peak of occupied taxis, constant over the day | Not used any more in the final run | Assumption | `scripts/run_fleet_live.py`, `run_fleet_empty.py` | Yes at 1.0 / 1.5 / 2.0 (older runs, note 11) |

## 5. The simulated city

| Parameter | Value | Status | Where | Tested? |
|---|---|---|---|---|
| Time step | 5 minutes (1/12 hour) | Setting | `DT` in `scripts/fleet.py` | No |
| Warm-up before measuring | 12 hours | Setting | `WARMUP_H` | No |
| Measured period | One week per run | Setting | `simulate_fleet` | No |
| Clients | Arrive by zone as a Poisson process, mean = observed pickups per hour of the zone at that weekday and hour (scale 1) | Assumption | `simulate_fleet` | No |
| Who gets the client | Chosen at random among the idle taxis of the zone | Assumption | `simulate_fleet` | No |
| A client who finds no taxi | Lost | Assumption | `simulate_fleet` | No |
| Trip destination | Drawn from the observed flows of the zone at that weekday and hour | Data | `scripts/simulator.py` | n/a |
| Trip duration | Mean duration of the pair of zones at that hour (not by weekday) | Data | `scripts/simulator.py` | No. No traffic jams, no accidents, no weather. |
| Duration of an empty drive | Same as a loaded trip on the same pair of zones and hour | Assumption | `scripts/simulator.py` | No |
| Distance between zones | Mean distance of the loaded trips of 2022-2024 on that pair; missing pairs = duration × mean speed, then the mean of all | Data, used as a stand-in | `data/processed/zone_pair_distance.parquet`, `scripts/simulator.py` | No. Also used for the held-out year. |

## 6. Policy and learning (final run)

| Parameter | Value | Status | Where | Tested? |
|---|---|---|---|---|
| What a taxi sees | Weekday, hour, its zone, and how crowded its zone is | Assumption | `Live` in `scripts/fleet.py` | No |
| Crowd measure | Other idle taxis in the zone ÷ clients per hour of the zone | Assumption | `Live.__call__` | No |
| Crowd classes | 4, with edges at 0.15, 0.5 and 1.5 | Assumption (not tuned) | `CROWD_EDGES` | **Not yet** |
| Possible moves | Stay, or go to one of the 8 nearest zones | Assumption | `N_NEIGHBORS` in `scripts/simulator.py` | One taxi only: 4 / 8 / 12 zones (+10 % / +16 % / +17 %). Not in the fleet. |
| When a taxi decides | At the end of each trip and at each new hour | Assumption | `simulate_fleet` | No |
| **What it tries to do (reward)** | **Maximise the hours with a client, so cut the empty time** | Assumption (team objective: fewer empty trips for the fleet) | `objective="busy_time"` in `scripts/run_cv.py` | Compared with the income objective in `run_fleet_empty.py` (note 11) |
| Discount per hour | 0.70 | Chosen on train (one-taxi income, note 06) | `GAMMAS` in `scripts/run_policy.py`, read from `policy_tuning.csv` | Yes, 0.70 / 0.80 / 0.90 / 0.95 for one taxi; not for the fleet |
| Training length | 40 episodes, each a 12 h warm-up and one week | Setting (not tuned) | `EPISODES` in `scripts/run_cv.py` | **Not yet.** The curve is flat from about episode 25 (note 11). |
| Random moves during training | 30 % falling linearly to 5 % | Setting | `train_live` in `scripts/fleet.py` | No |
| Learning rate | max(0.02, visits^-0.6) | Setting | `LR_MIN` in `scripts/policy.py`, `Live.__call__` | No |
| Random moves at evaluation | 5 % | Assumption (added after a first run, see note 11) | `EVAL_EPS` in `scripts/run_cv.py` | No |
| Runs per evaluation | 3, different random draws; the table shows their mean | Setting | `N_SEEDS` | n/a |
| One table for all the taxis | Yes (shared policy, learned while the fleet runs) | Assumption | `Live` | n/a |

## 7. Baselines

| Baseline | Rule | Where |
|---|---|---|
| B2, stay put | The taxi never moves | `stay` in `scripts/simulator.py` |
| B1, highest-demand zone | Go to the zone with the most pickups at that weekday and hour, computed on the training years; not limited to the 8 neighbours | `highest_demand`, `best_zones` in `scripts/simulator.py` |
| Local greedy (older runs only) | Go to the neighbour with the best expected fare per idle taxi minus the drive cost | `LocalGreedy` in `scripts/fleet.py` |

## 8. Parameters of the older runs only

| Parameter | Value | Status | Where | Used by |
|---|---|---|---|---|
| Trips per hour of a taxi that stays put | 2 | Assumption | `TRIPS_PER_HOUR_TARGET` in `scripts/simulator.py` | One-taxi and equilibrium-fleet runs (notes 05 to 09) |
| Competition factor α | 1.218 (calibrated to that target) | Calibrated | `calibrate_alpha` | One-taxi run |
| Cap on pickups per taxi per hour | None (12 and 20 tested) | Assumption | `lambda_cap` | One-taxi run |
| Taxis per evaluation run | 3,000 | Setting | `N_TAXIS` in `scripts/run_policy.py` | One-taxi run |
| Fleet of the equilibrium run | 1,000 taxis, demand scaled to 2 trips per hour | Assumption | `scripts/run_fleet.py` | Note 09 |
| Softmax temperature | 3.0 USD | Setting | `TEMP` in `scripts/fleet.py` | Note 09 |
| Damping of the equilibrium | 0.5 | Setting | `DAMPING` in `scripts/fleet.py` | Note 09 |

## 9. What the parameters do not cover

- No weather, traffic, events or real-time fuel price. Fuel is a flat cost per km.
- No drivers: shifts, breaks and preferences are not modelled, except through the fleet profile.
- Only yellow taxis: Uber, Lyft and green taxis are not in the demand or the fleet.
- Distances are those of loaded trips, not the real empty-drive path.

## History of changes

| Date | Change |
|---|---|
| 2026-11-09 | Cost of driving empty 8 → 12.5 USD per 100 km (fuel 0.10 to 0.15 USD/km). Results of notes 04 to 11 were not rerun. |
| 2026-11-09 | Fleet: from "1.5 × peak of occupied taxis, constant" to the number of taxis on duty by weekday, hour and year from the TLC monthly report. |
| 2026-11-09 | Cross-validation by year added (3 folds + final test). |
