# 10 â€” Project journal

This note is the running summary of the whole project: what was built, what was decided and why, what the results show, and what they do not show. It is updated as decisions are taken. Detailed method is in notes 01 to 09; this note links to them and does not repeat them. Entries in the log at the end are dated, and existing entries are not rewritten, only corrected with a new dated line.

## The question

Can an idle taxi earn more by moving between zones than by staying where its last passenger left it? And if many taxis move, does the gain survive?

## What the project claims, and what it does not

| Claim | Status | Where |
|---|---|---|
| A learned policy can decide when and where a single taxi should move, and earns more than the two simple rules, on data it did not see in training. | **Supported in the simulator.** +16 % over the better baseline on 2025-2026 at the base case (59.4 vs 51.1 USD per taxi-hour). The gap changes from +9 % to +30 % with the trips-per-hour assumption. | [06](06-policy.md), [07](07-first-results.md) |
| The same policy keeps its advantage when many taxis share the demand. | **Not supported.** On 2025-2026 at the base case, staying put (54.6) beats the fleet policies (53.3 greedy, 47.9 equilibrium). The gain exists only when demand per taxi is low. | [09](09-fleet.md) |
| The gain is a general result. | **No.** It is an upper bound for a single taxi and depends strongly on the number of clients per taxi. | [07](07-first-results.md), [09](09-fleet.md) |
| The numbers in dollars are income a real taxi would earn. | **No.** They are simulator outputs under team assumptions. No check against real driver income has been made. | [08](08-parameters.md) |

## Data and split

- Source: NYC TLC yellow taxi trip records, monthly files, January 2022 to September 2026 (see the README and [01](01-data-cleaning.md)).
- **Train: 2022-2024.** Used to compute fares, demand, flows, durations and distances; to learn the policy; to choose the discount factor; and to calibrate the demand scale.
- **Test: 2025-2026.** Used only to evaluate. Nothing was chosen on it.
- Caveat: the discount factor was chosen on the train period, so the train results are optimistic and are not evidence (see [06](06-policy.md)).

## What was built, in order

| Step | Commit date | What it is | Note |
|---|---|---|---|
| Repository and data download | 2026-11-04 | Structure, README, download script, data kept out of git | README |
| Data cleaning rules | 2026-11-05 | Which trips are kept, what is blanked | [01](01-data-cleaning.md) |
| Features | 2026-11-05 | Variables per trip | [02](02-features.md) |
| Aggregation | 2026-11-05 | Demand and flows per time slot and zone | [03](03-aggregation.md) |
| Baselines | 2026-11-05 | B1 highest-demand zone, B2 stay put | [04](04-baseline.md) |
| Zone simulator | 2026-11-05 | One taxi, with pickups, trips and empty drives | [05](05-simulator.md) |
| Q-learning policy | 2026-11-05 | One taxi, 9 actions, tabular values | [06](06-policy.md) |
| Sensitivity analysis | 2026-11-07 | Four assumptions varied one at a time, policy retrained each time | [07](07-first-results.md) |
| First results note | 2026-11-07 | Results and their limits | [07](07-first-results.md) |
| Parameter reference | 2026-11-08 | Every parameter, its origin and tested values | [08](08-parameters.md) |
| Fleet simulator and policy | 2026-11-08 | 1,000 taxis sharing demand, equilibrium iteration | [09](09-fleet.md) |

## Results

### One taxi (train 2022-2024, test 2025-2026)

Net USD per taxi-hour, mean of 3 runs of 3,000 taxis, base case.

| Parameters | B1 highest-demand zone | B2 stay put | Q-learning policy |
|---|---|---|---|
| Train (in-sample) | 36.7 | 35.9 | 54.4 |
| Test (out-of-sample) | 39.8 | 51.1 | 59.4 |

The policy sends about 20 % of idle taxis elsewhere, mostly in the early morning (3 h to 5 h), towards central Manhattan. Its empty-driving cost is about 0.15 USD/h, against 2.2 for B1. B1 is better than the policy around 1 h to 4 h, because it can reach airports that the policy cannot reach in one move.

### Sensitivity (one taxi, test period)

| Assumption | Values | Policy | Best baseline | Gap |
|---|---|---|---|---|
| Trips/h, taxi that stays put | 1.5 / **2** / 2.5 | 50.8 / **59.4** / 66.6 | 39.1 / **51.1** / 61.3 | +30 % / **+16 %** / +9 % |
| Empty-travel cost, USD per 100 km | 4 / **8** / 16 | 59.5 / **59.4** / 59.2 | 51.1 in all | +16 % in all |
| Reachable neighbour zones | 4 / **8** / 12 | 56.3 / **59.4** / 59.9 | 51.1 in all | +10 % / **+16 %** / +17 % |
| Pickup cap per taxi per hour | 12 / 20 / **none** | 55.0 / 57.0 / **59.4** | 49.4 / 50.4 / **51.1** | +11 % / +13 % / **+16 %** |

Bold is the base case. The policy is ahead in every setting, but this is still the one-taxi world.

### Fleet of 1,000 taxis (train 2022-2024, test 2025-2026)

Net USD per taxi-hour, mean over the day, mean of 5 runs. Target = trips per hour of a fleet that never moves, which sets the demand scale.

| Target | Parameters | B2 stay put | Fleet, greedy | Fleet, equilibrium | One-taxi policy |
|---|---|---|---|---|---|
| 1.0 | 2022-2024 | 17.8 | 37.5 | 34.5 | 31.6 |
| 1.0 | 2025-2026 | 41.4 | 44.7 | 41.0 | 40.5 |
| 2.0 (base) | 2022-2024 | 36.9 | 43.5 | 41.3 | 43.6 |
| 2.0 (base) | 2025-2026 | **54.6** | 53.3 | 47.9 | 49.1 |
| 2.5 | 2022-2024 | 46.6 | 47.4 | 44.9 | 48.7 |
| 2.5 | 2025-2026 | 60.2 | 57.6 | 51.9 | 53.6 |

Reading: the more clients per taxi, the less moving pays. On the base case of the test period, no policy beats staying put. Taxis that follow the one-taxi policy crowd into a few zones (about 10 % of idle taxis in Midtown Center, 11 % at LaGuardia, against 2.5 to 4 % of demand). The equilibrium policy is never better than its greedy version. Whether the remaining imbalance across zones is real or simulation noise has not been checked.

## Decisions log

Decisions reconstructed from the notes and commits. Each one has a reason and a cost. New decisions go at the bottom of this table, with a date.

| Date | Decision | Reason | Cost or open point | Source |
|---|---|---|---|---|
| 2026-11-05 | Keep zero-distance and zero-fare trips for demand; blank their distance and fare | They are real pickups; blanking keeps them in demand counts | Their fare and distance are not usable | [01](01-data-cleaning.md) |
| 2026-11-05 | Distances in miles converted to km (1.609344) | TLC `trip_distance` is in miles | Without it, cost is understated by about 40 % | [08](08-parameters.md) |
| 2026-11-05 | Empty-travel cost 8 USD per 100 km | Team assumption; no data on empty drives | Tested at 4 and 16 | [08](08-parameters.md) |
| 2026-11-05 | Distance between zones from loaded trips, 2022-2024 | Empty drives are not observed | A proxy | [04](04-baseline.md) |
| 2026-11-05 | Competition modelled by a coefficient alpha, calibrated to 2 trips/h for a taxi that stays put | No data on other taxis | The main source of uncertainty | [05](05-simulator.md) |
| 2026-11-05 | Policy reaches the 8 nearest zones only | Keeps the action set small | Tested at 4 and 12: little change | [06](06-policy.md) |
| 2026-11-05 | Discount factor 0.70 per hour | Best of four values on the train period | Chosen in-sample; values below 0.70 not tried | [06](06-policy.md) |
| 2026-11-07 | Policy learned on 2022-2024 only, evaluated on 2025-2026 | Avoid using the test period for anything | None | [06](06-policy.md) |
| 2026-11-07 | Report the sensitivity results in note 07 with the base case in bold | Show that the gain depends on assumptions | The 16 % figure needs its context | [07](07-first-results.md) |
| 2026-11-08 | Fleet: 1,000 taxis, demand scale calibrated to 10.1 on 2022-2024 | A fleet that never moves should make the same trips per taxi as one taxi | Scale is a calibration; same scale reused on 2025-2026 | [09](09-fleet.md) |
| 2026-11-08 | Fleet policy learned by equilibrium iteration (8 rounds, damping 0.5) | Taxis compete; the one-taxi policy ignores that | Not better than its greedy version | [09](09-fleet.md) |
| 2026-11-08 | Equilibrium policy samples actions with temperature 3 USD | Stops all taxis going to the same zone | Temperature not tuned; costs about 2 USD/h | [09](09-fleet.md) |
| 2026-11-08 | Commit the fleet work in two commits (simulator and policy support; fleet model and notes) | Keep the history readable | None | git history |
| 2026-11-08 | Drop the 2-trips-per-hour calibration for the live fleet; demand scale 1, fleet size = 1.5 x peak occupied taxis (3,480) | Trips per hour should be a result; peak occupied taxis is the minimum fleet that can serve the demand | The 1.5 factor is an assumption; 1.0 and 2.0 shown | [11](11-live-fleet.md) |
| 2026-11-08 | Taxis share one Q table with a crowd bin (other idle taxis / clients per hour, 4 bins) and learn while the fleet runs | Taxis must react to each other | Bins, 5 % random rate and 40 episodes not tuned | [11](11-live-fleet.md) |
| 2026-11-08 | **Direction set by the team lead:** the objective of the next model is to *reduce empty travel*, not to maximise income, and the unit is the *fleet*, not the individual driver | The question is about fleet efficiency; an individual-income objective makes taxis compete and herd | Notes 06, 09 and 11 optimise income per taxi; they must be redone with a fleet-level objective (for example empty kilometres or empty time per fare, with the demand served as a constraint) | team lead, to be written up in a new note |

## Limitations

Ordered by how much they change the conclusion.

1. **One taxi at a time in the main model.** No taxi affects another. This makes the one-taxi gains an upper bound. The fleet model tests it and the gain shrinks.
2. **The policy does not see other taxis in real time.** It adapts to an average number of taxis per zone, hour and weekday, not to a crowd on a given day.
3. **The key assumption is a team choice.** Two trips per hour for a taxi that stays put sets everything, and the gain varies from +9 % to +30 %.
4. **The demand scale is calibrated, not measured.** In the fleet it is 10.1; in the one-taxi model, alpha is 1.218. The two are not directly comparable.
5. **Same demand scale on both periods.** The 2025-2026 gap comes partly from more clients per taxi, not only from behaviour.
6. **Means, not distributions.** Trip durations, fares and distances are averages by zone, weekday and hour. Their spread, which matters for waiting and revenue, is ignored.
7. **Observed pickups are the whole demand.** Riders who give up or go unserved are not in the data.
8. **Empty-drive distance is a proxy**, from loaded trips. The driver's time is not priced.
9. **Only 8 nearest zones**, so a taxi cannot reach an airport in one move. This is why B1 beats the policy around 1 h to 4 h.
10. **Lookup table, no generalisation.** The policy does not adapt to a demand pattern it has not seen, except through its current state.
11. **Short horizon** (about three hours with the 0.70 discount).
12. **Tuning in-sample.** The discount was chosen on the period the policy was trained on.
13. **Fleet settings not tuned.** Temperature, damping, number of rounds and discount are not optimised for the fleet.
14. **Equilibrium not fully converged.** Income is stable after round 3, but the taxi distribution still moves by about 0.9 taxis per zone per round.
15. **No validation against real income.** No result has been checked against actual driver earnings.

## Open questions and next steps

- Decide how to present the result. The +16 % figure alone would mislead without the fleet section.
- Update note 06: its status line ("sensitivity partly run") is out of date, since note 07 has the full table.
- Check whether the equilibrium policy converges with more rounds or other seeds.
- Run the fleet sensitivity (cost, neighbour zones, discount) so that the fleet result has the same robustness checks as the one-taxi result.
- Decide whether the one-taxi result is worth keeping as the headline, or whether the fleet result should be.

## Log

Append new entries at the bottom, one line each, with the date. Do not rewrite older lines.

- 2026-11-08: Journal created from notes 01 to 09 and the git history. Fleet work committed and pushed (`891c08d`, `5d31389`).
- 2026-11-08: Live fleet (note 11) run at 3 fleet sizes. It beats the one-taxi policy by 31 to 36 % on 2025-2026 and is first in every row, but absolute levels are low (about 1 trip per taxi-hour, two thirds of pickups served) because clients are lost when no idle taxi is in their zone. Not committed yet.
- 2026-11-08: Team lead decision recorded: next model minimises empty travel for the whole fleet (one objective, shared decisions), not income per driver. Notes 06, 09 and 11 stay as the income-based work. Live fleet work (note 11) pushed.
- 2026-11-08: Team lead correction: the empty-travel metric is empty *time* (time without a client: waiting plus empty driving), not empty km. A fleet-size choice is also required; open point, see the next note.
- 2026-11-08: Team lead choices: fixed fleet size (1.0, 1.5, 2.0 x peak occupied taxis, same for every policy). Built the empty-time fleet (`run_fleet_empty.py`, `plot_fleet_empty.py`; reward = hours with a client, shared table with a crowd bin, no dispatcher yet). Test period, base size: empty time 0.727 against 0.735 for the income objective and 0.841 for staying put; served share 67 %. Graphs in `reports/figures/fleet_empty_*.png`. Not written up as a note, not committed.

- 2026-11-09 — Final goal restated: a fleet that adapts to the other taxis (shared live policy, objective empty time). Added cross-validation by year (leave one year out in 2022-2024) and a final test on 2025-2026, against B1 and B2. Learned policy: empty share 0.75-0.79 on the three validation years and 0.73 on test, against 0.84-0.95 for B2 and about 0.97 for B1. `build_transitions.py` now keeps the year. See [12](12-cross-validation.md). Limit: parameters were fixed before the folds.

- 2026-11-09 — Empty-travel cost set to 0.125 USD/km (12.5 USD per 100 km), the middle of the 0.10 to 0.15 USD/km fuel price checked for New York; it was 8 USD per 100 km. Cross-validation rerun: empty and served shares unchanged (the cost is not in the empty-time reward), net income lower (learned policy on test 19.04 USD/h, B1 1.46). Results of notes 04 to 11 used 8 USD per 100 km and were not rerun; `scripts/baselines.py` still has 8 / 100.

- 2026-11-09 - Fleet now follows the TLC monthly report (`data/raw/tlc_monthly_report.csv`, added to `download_data.py`): taxis on duty by weekday, hour and year, hourly shape proportional to occupied taxis (assumption). Cross-validation rerun. Empty share, learned policy / stay put: val 2022 0.701 / 0.759, val 2023 0.716 / 0.767, val 2024 0.713 / 0.746, test 2025-2026 0.699 / 0.709; B1 about 0.95. The gain over stay put is smaller than in the constant-fleet run and nearly disappears on the test; the policy is worse than staying put between about 6 h and 16 h. See [12](12-cross-validation.md), [13](13-fleet-size.md). All parameters are listed in `docs/parameters/README.md`.
