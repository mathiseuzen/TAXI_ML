# 00 — Project journal

This note is the running summary of the project since the restart of 2026-11-19: what was decided and why, what the results show, what they do not show, and what is still open. Method is in notes 01 to 03; this note links to them and does not repeat them. Log entries at the end are dated. Existing entries are not rewritten, only corrected with a new dated line.

## The question

Can the NYC yellow and green taxi fleets, at their real size, spend less of their on-duty time without a client if idle taxis are told where to wait? The measure is the empty share of the whole fleet; the share of clients served is reported next to it. Driver income is not the objective.

## The old work

Everything before 2026-11-19 (income objective, single taxi then 1,000 taxis, 5-minute simulator) was in `archive/`. It was removed from the repo on 2026-11-29 and stays in git history (last in commit `c2be716`). Its results are **not comparable** with the new ones. Why its simulator overstated empty time: [02](02-simulator.md#why-the-archived-simulator-overstated-empty-time).

## Data and split

- Source: NYC TLC yellow and green trip records, January 2022 to September 2026, 57 monthly files each; zone lookup; zone shapefile; TLC monthly industry report ([01](01-data.md)).
- 198,902,279 of 204,700,890 trips kept (97.2 %).
- **Train 2022-2023**: training days, demand forecast, empty-drive travel times.
- **Validation 2024**: choice of the model checkpoint.
- **Test 2025-2026**: final comparison, once.

## Decisions log

New decisions go at the bottom, with a date.

| Date | Decision | Reason | Cost or open point | Source |
|---|---|---|---|---|
| 2026-11-19 | Restart from the raw dataset; move the old code, notes and figures to `archive/` | User decision | Old results are not reused and not comparable | User |
| 2026-11-19 | Objective: minimise the fleet's empty time (on-duty time without a client) by moving idle taxis where demand is; not driver income | User decision (key choice) | Individual reward vs fleet objective, see limits | User |
| 2026-11-19 | Both yellow and green taxis | User decision | Green fleet is small (45 to 74 on the road), so fleet numbers are mostly yellow | User |
| 2026-11-19 | Fleet of real size, from the TLC monthly report (on the road = vehicles per day × hours per vehicle / 24, yearly mean) | User decision | The report has no hourly figure: the hourly profile is an assumption (SHAPE_MIX) | User; [02](02-simulator.md#fleet-size-and-profile) |
| 2026-11-19 | Train on Kaggle: zip of the compact tables and the code (`kaggle/build_dataset.py`) + notebook (`kaggle/taxi_fleet_train.ipynb`) | User decision | Results only after the Kaggle run | User |
| 2026-11-19 | A map window to watch the taxis (`python -m taxi.viz`) | User decision | None | User |
| 2026-11-19 | Cleaning: zones 1-263, duration 1-180 minutes, pickup inside the file's month; nothing else filtered | Durations feed the simulator; fares are not used, so a trip is a client whatever its fare | 1 and 180 minutes are project choices | [01](01-data.md#cleaning-rules) |
| 2026-11-19 | Split train 2022-2023 / validation 2024 / test 2025-2026, chronological (the old project used train 2022-2024 / test 2025-2026) | A validation year to choose the model without touching the test years | One training year less | [01](01-data.md#split) |
| 2026-11-19 | Simulator: 1-minute steps; clients wait up to 10 minutes and are matched ring by ring in the 8 nearest zones within 10 minutes | The old rule (same zone only, lost at once) overstated empty time | Patience and radius are assumptions, not tuned | [02](02-simulator.md) |
| 2026-11-19 | Empty-drive times from observed loaded trips (pairs with ≥ 3 trips), else straight-line distance at the median speed of the hour + 2 minutes | Empty drives are not observed | A proxy | [02](02-simulator.md#travel-times-and-trip-durations) |
| 2026-11-19 | Fleet profile SHAPE_MIX = 0.5 (half occupied-taxi curve, half flat) | Reason: to be confirmed | Directly moves the empty share; no sensitivity run yet | [02](02-simulator.md#fleet-size-and-profile) |
| 2026-11-19 | Green taxis may move only to zones with ≥ 0.5 green pickups per day (137 zones) | Green taxis may not pick up street hails in the Manhattan core and at the airports (code comment) | Matching does not apply the restriction | [02](02-simulator.md#green-taxis) |
| 2026-11-19 | Learned policy: one Double DQN with dueling head and zone embedding, shared by every taxi of both colours; 9 actions (stay or one of 8 nearest zones) | Implementation choice | Settings not tuned | [03](03-model.md) |
| 2026-11-19 | Reward = minus the taxi's empty hours between two decisions; discount γ^hours with γ = 0.8 per hour (semi-Markov) | Matches the objective in time units; decisions are not evenly spaced | Reward is per taxi, not per fleet | [03](03-model.md#reward-and-discount) |
| 2026-11-19 | Going off duty is a cut, not a terminal state: the last transition bootstraps on the state the taxi left in (`done` = 0) | Off duty is drawn at random by the simulator, not chosen by the taxi; a terminal value 0 with all rewards negative would make idling look good when the fleet shrinks | The bootstrap value is an estimate of a future that is not simulated | Coordinator; [03](03-model.md#reward-and-discount) |
| 2026-11-19 | Model checkpoint chosen on the lowest fleet empty share over 8 fixed 2024 days | Keep the test years for the final comparison only | Served share not used in the choice | [03](03-model.md#model-choice-on-validation-days) |
| 2026-11-19 | Three baselines: B0 stay, B1 hotspot, B2 balance; same days and seeds for every policy | B0 lower bound, B2 the rule to beat | B2 settings: how chosen to be confirmed | [03](03-model.md#baselines) |
| 2026-11-29 | Remove `archive/` from the repo (kept in git history, commit `c2be716`) | Cleanup before the report; its results are not comparable | Old notes only reachable through git | Lead |
| 2026-11-29 | Two new features per candidate: clients lost in the zone in the last ~30 min (`sim.lost`, decay 30 min) and the B2 pressure; `N_PER` 8 → 10, `N_FEAT` 82 → 100 | Run 1 loses about 5 % of clients at every hour with 55 % of on-duty time idle; the network did not see where clients are lost | The run-1 model still runs: the loader keeps its first 8 features per candidate | Lead; [03](03-model.md#state-what-an-idle-taxi-sees) |
| 2026-11-29 | Move penalty back to 0 (run 2 used 0.5) | The metric does not count a repositioning minute differently from a waiting minute | None | Lead; [03](03-model.md#reward-and-discount) |
| 2026-11-29 | DQN ensemble: seeds 0 and 1 on two Kaggle GPU notebooks in parallel, Q-values averaged (`NumpyPolicy("a.npz+b.npz")`) | Less dependence on one training run | Two GPU sessions | Lead; [03](03-model.md#network) |
| 2026-11-29 | Two fleet-level methods: B3 flow (`taxi/flow.py`, centralised min-cost rebalancing, no learning) and ES (`taxi/es.py`, Evolution Strategies on the fleet empty share itself) | On-duty time is fixed, so the empty share falls only by serving more trips; ES answers "individual reward, fleet objective" | Results after run 3 | Lead; [03](03-model.md#run-3-plan-decided-2026-11-29) |
| 2026-11-29 | Final choice among all methods on validation (2024) days only; test (2025-2026) run once, in the final notebook `04_final` | Keep the test years out of every choice | Run 1 already ran its test table; run 3 adds one final test run | Lead; [03](03-model.md#model-choice-on-validation-days) |
| 2026-11-29 | Taxis deciding in the same minute decide in `DECISION_CHUNKS` = 4 groups, each seeing the moves of the previous ones | Taxis of one zone do not all pick the same move (code comment) | Run-1 figures were simulated without it | Code (`taxi/sim.py`); [02](02-simulator.md#one-simulated-day) |
| 2026-11-29 | Final policy: **B3 ES** (planner B3 with its 5 settings learned by ES) | Lowest empty share on the 16 validation days; confirmed on test | More empty driving than B2 (27.8 % vs 16.0 % of on-duty time) | `04_final`, `chosen.txt` |

## Results

### Calibration of the simulator (baselines, yellow)

| Policy | 2025-01-11: empty | served | 4 test days: empty | served |
|---|---|---|---|---|
| B0 stay | 0.742 | 0.596 | 0.641 | 0.776 |
| B1 hotspot | 0.620 | 0.900 | 0.597 | 0.883 |
| B2 balance | 0.604 | 0.932 | 0.577 | 0.917 |
| Reality (TLC report, 2025-2026) | about 0.52 | all observed trips | about 0.52 | all observed trips |

B0 is too high because real drivers move; B2 is about 6 points above reality. Details: [02](02-simulator.md#calibration-check).

### DQN against the baselines (run 1)

28 test days, both colours: B2 0.573 empty / 0.915 served, DQN 0.557 / 0.940. The DQN beats B2 on 28 of 28 days, mean −1.55 points of empty share, 95 % interval [−1.85, −1.28]. It gains by serving more clients and drives empty more than twice as often. Details and validation figures: [03](03-model.md#results-of-run-1).

### Run 3

Final notebook `04_final`, whole fleet. Val: 16 days of 2024 (choice). Test: 28 days of 2025-2026, run once; difference with B2 paired by day, 95 % bootstrap interval.

| Policy | Val empty | Test empty | Served | Empty driving | − B2 (points) | 95 % interval | Days better |
|---|---|---|---|---|---|---|---|
| B0 stay | 0.675 | 0.637 | 0.768 | 0.083 | +6.46 | [+5.53, +7.47] | 0/28 |
| B1 hotspot | 0.617 | 0.589 | 0.890 | 0.194 | +1.70 | [+1.38, +2.00] | 1/28 |
| B2 balance | 0.602 | 0.573 | 0.914 | 0.160 | 0 | | |
| B3 flow | 0.567 | 0.536 | 0.962 | 0.232 | −3.64 | [−3.89, −3.37] | 28/28 |
| **B3 ES** (chosen) | **0.557** | **0.526** | **0.970** | 0.278 | **−4.63** | [−5.01, −4.24] | 28/28 |
| ES (linear, from B2) | 0.594 | 0.561 | 0.935 | 0.351 | −1.12 | [−1.35, −0.93] | 28/28 |
| v1 (run-1 DQN) | 0.587 | 0.556 | 0.940 | 0.223 | −1.61 | [−1.88, −1.34] | 28/28 |
| DQN s0 (run 3) | 0.587 | 0.558 | 0.940 | 0.256 | −1.50 | [−1.80, −1.23] | 28/28 |

- B3 ES − hand-tuned B3 on test: −0.99 points [−1.19, −0.80], 28 of 28 days.
- Same ranking on validation and test (v1 and DQN s0 tied).
- Sensitivity (12 test days, 10 changed settings): B3 ES beats B2 in every setting (−3.6 to −5.7 points) and beats B3 flow on all 132 (setting, day) pairs.
- Only seed 0 of the DQN was trained: the seed-1 notebook never got a Kaggle GPU, so there is no ensemble.
- Outputs: `outputs/run3/`; figures: `report/figures/`; report: `report/main.pdf`.

## Limitations

1. **Individual reward, fleet objective**: a taxi can take a client another taxi would have served ([03](03-model.md#limits)).
2. **Same counts within a minute**: taxis deciding in the same minute see the same numbers and can make the same move (since 2026-11-29 only inside one of 4 groups).
3. **Demand = observed pickups**: unserved real demand is not in the data.
4. **SHAPE_MIX profile**: the hourly fleet profile is an assumption.
5. **Mean durations with lognormal noise**; empty drives use loaded-trip times.
6. **Settings not tuned**: simulator constants, DQN settings, B2 settings.
7. **Paired clients** (corrected 2026-11-29; this line used to say the clients diverge between policies): the clients come from their own random generator, so with the same seed every policy meets the same clients ([03](03-model.md#evaluation-protocol)).

## Open questions

- Sensitivity of the empty share to SHAPE_MIX, PATIENCE and MATCH_RADIUS.
- Should the model choice also require a minimum served share?
- Speed of one simulated day: 2.2 s reported in development, 6 to 8 s in the recheck of 2026-11-19 ([02](02-simulator.md#speed)).
- The validation run of the notebook (`--split val --days 16`, seed 11) can share days with the 8 model-choice days (seed 7), so it is not an independent check of the chosen model.

## Log

- **2026-11-19** Restart on branch `refonte`; old work moved to `archive/`. New package `taxi/` (download, prepare, sim, policies, model, train, evaluate, report, viz) and Kaggle files.
- **2026-11-19** `python -m taxi.prepare`: 198,902,279 of 204,700,890 trips kept; demand 6,000,075 rows, od 4,556,268 rows, four tables about 34.6 MB.
- **2026-11-19** Baseline calibration run (one day and 4 test days), rechecked with the current code: figures above.
- **2026-11-19** Off-duty transitions changed from terminal to cut in `taxi/train.py`.
- **2026-11-19** Notes 00 to 03 written.
- **2026-11-19** Run 1 on Kaggle (500 days): results above; model kept as `models/dqn_v1.npz`. Paired day-by-day comparison added (`taxi.noise`).
- **2026-11-29** Run-3 plan decided (lead): two new features, move penalty 0, DQN ensemble of seeds 0 and 1, B3 flow and ES, choice on 2024 only, test once in `04_final`. Kaggle now gets only the data tables as a dataset; each notebook carries the code.
- **2026-11-29** `archive/` removed from the repo (last in `c2be716`); notes 00 to 03 and the README brought up to date.
- **2026-11-29** Run 3 done on Kaggle (01, 03, 05, then 04; 02 never got a GPU). Chosen on validation: B3 ES; test −4.63 points vs B2, 28/28 days. Report filled and compiled.
