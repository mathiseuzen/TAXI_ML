# 05 — Simulator

The simulator lets a policy drive a taxi for many hours and measures what it earns, with the same rules for every policy. It is in `scripts/simulator.py`. `scripts/run_simulator.py` replays the two baselines of [04-baseline](04-baseline.md) in it.

It is zone-level: a taxi is always in one TLC zone, and all quantities come from the tables described in [03-aggregation](03-aggregation.md).

## Inputs

| Table | Built by | Used for |
|---|---|---|
| `yellow_demand_hourly.parquet` | `build_aggregates.py` | Pickups per hour of each zone, and the average fare. |
| `yellow_transitions.parquet` | `build_transitions.py` | Where trips end up, and how long they take, by weekday, hour, pickup zone and dropoff zone. |
| `zone_pair_distance.parquet` | `zone_pair_distance.py` | Distance between two zones, from 2022-2024. |

`yellow_transitions.parquet` is the flows table with the date summed out: one row per split, weekday, hour, pickup zone and dropoff zone, with `trips`, `duration_sum` and `duration_n`. It has 5,329,504 rows, against 75,884,315 for the flows table, so it loads in memory. The script checks that the trip total (199,143,476) is unchanged.

The simulator is built for one split. `train` uses 2022-2024 and `test` uses 2025-2026, each with its own demand, fares, flows and durations. Distances always come from 2022-2024.

## What happens in one step

A taxi is idle in zone `z`, at a weekday and an hour.

1. **Decision.** The policy picks a target zone `x`. If `x = z`, the taxi stays.
2. **Empty drive.** If `x ≠ z`, the taxi drives for the average duration of trips from `z` to `x` at that hour, and pays `distance(z, x) × COST_PER_KM` (0.125 USD/km since 2026-11-09; the results below used 0.08). Distance in km is the TLC distance in miles × 1.609344.
3. **Wait.** In `x`, the wait for a client is exponential with rate `α × R`, where `R` is the number of pickups per hour of zone `x` at that weekday and hour. The rate is constant inside the hour. If no client comes before the end of the hour, the taxi stays idle until the next hour and the policy decides again. The rate can optionally be capped (`lambda_cap`, none by default); see [06-policy](06-policy.md).
4. **Trip.** The dropoff zone is drawn from the observed flows of `x` at that slot. The trip lasts the average duration of that pair at that hour. The taxi earns the average fare of zone `x` at that slot.
5. The taxi is now idle in the dropoff zone, and the loop restarts.

A dropoff in an excluded zone (Newark, Unknown, Outside of NYC), 0.8 % of trips, leaves the taxi in the pickup zone.

An episode lasts 24 hours from a random weekday, hour and starting zone. The starting zone is drawn from the pickup share of the starting slot. A trip counts when it starts before the end of the episode. Results are in USD per taxi-hour, by hour of day.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Empty-travel cost | 0.125 USD per km (12.5 USD per 100 km) | Team check of fuel price, 0.10 to 0.15 USD/km. The results of this note used 0.08 USD/km (8 USD per 100 km) and were not rerun. |
| A taxi that stays put makes 2 trips per hour on average | **Apply**, to set `α` | Team decision. `α` cannot be measured: the data has no fleet size. |
| Targets for a learned policy: the 8 nearest zones | **Apply** | Team decision, K = 8. Stored as `env.NEIGH`. The baselines are not limited to it: B1 goes to any zone. |
| Mean durations, not random ones | **Apply** | Keeps the simulator simple. The variance of durations is ignored. |
| Fare = average fare of the pickup zone at the slot | **Apply** | Same unit as in the baselines. |

## The competition parameter `α`

The demand table counts the pickups of all taxis. `α` turns that into the rate at which one taxi gets clients. It is calibrated once, on the train parameters, so that a taxi that never repositions makes 2 trips per hour averaged over the day. The test run reuses the same `α`.

**Result: `α = 1.218`.** (The bisection itself is noisy: another run of the same calibration gave 1.24.) This is above 1, so `α` cannot be read as the share of a zone's pickups that one taxi captures: a taxi would get more than all the recorded pickups. The reason is that a taxi that stays put ends up in the zone where its last passenger got out, and 173 of the 260 zones have, on average, fewer than one pickup per hour. With `α = 1` a stay-put taxi makes 1.89 trips per hour, so 2 trips per hour cannot be reached below 1. Read `α` as a calibration coefficient that makes the baseline match the 2 trips per hour target, not as a physical share.

## Results

Net USD per taxi-hour, 3,000 taxis, 24 hours, mean over the day. Seed 0.

| Parameters | Policy | Net USD per hour | Trips per hour | Empty cost per hour |
|---|---|---|---|---|
| train (2022-2024) | B1 highest-demand zone | 36.78 | 1.72 | 2.29 |
| train (2022-2024) | B2 stay put | 35.97 | 2.00 | 0.00 |
| test (2025-2026) | B1 highest-demand zone | 39.71 | 1.65 | 2.21 |
| test (2025-2026) | B2 stay put | 50.80 | 2.45 | 0.00 |

Noise: over five other seeds (1 to 5), the net income varies by about ±0.4 USD per hour. So the differences below are not noise.

**Reading.**

- **Train:** B1 and B2 are almost equal (about +0.8 USD per hour for B1). B1 earns more per trip but makes fewer trips per hour, because it spends time driving to the best zone.
- **Test:** B2 is clearly ahead, by about 11.1 USD per hour. Its income rises by 41 % between train and test, while B1's rises by 8 %.
- **This differs from the per-trip comparison in 04**, where B1 was ahead by about 8 USD per trip. The reason is time: 04 compares fares per trip, and the simulator compares income per hour. The empty drive costs both money and time.

**By hour of day** (`reports/figures/simulator_baselines_by_hour.png`, made by `scripts/plot_simulator.py`). B1 is ahead at night, roughly from 0 h to 5 h, where a stay-put taxi starves in a low-demand zone (0.7 to 1.6 trips per hour on train). From about 6 h to 23 h, B2 is ahead or equal, because the empty drive costs more time than the better zone brings. The shape is the same on train and test; on test, B2 is ahead of B1 for almost the whole day. The hourly curves are noisier than the daily means (3,000 taxis spread over 24 hours), and the dips of B1 follow the hours where its target zone changes, so small bumps should not be over-read.

**Why B2 rises so much on test:** `α` is fixed, so more pickups in a zone directly mean more trips for the single taxi. Demand is higher in 2025-2026 than in 2022-2024 (48.1 million trips in 2025 against 39.1 million in 2022). A stay-put taxi stranded in a low-demand zone gains the most. B1 goes to zones that are already busy, so extra demand helps it less. In reality the fleet and the competition may have changed too, which the simulator does not know.

## Limits

- **`α` is a fitted coefficient**, not a measured share. The simulator says nothing about how many taxis compete in a zone, or about queues at airports. B1 goes to JFK at night and gets clients at rate `α × R` immediately, as if it were the only taxi. This favours B1.
- **Fixed `α` across years.** The test result assumes the fleet did not grow with demand.
- **Missing distances.** Out of 67,600 zone pairs, 13,895 (train parameters) and 9,127 (test) have no distance after using the durations. They are set to the average distance. Most are pairs that are rarely or never travelled. Distances for 773 (train) and 5,541 (test) pairs were estimated from the pair duration and an average speed (29.9 and 34.7 km/h).
- **Durations are means.** No variability inside a pair.
- **One rate per hour.** The wait rate does not change inside an hour.
- **No fatigue or shift limits.** A taxi drives 24 hours.

## How to run

```bash
python scripts/build_transitions.py   # once, after build_aggregates.py
python scripts/run_simulator.py       # writes reports/simulator_baselines_by_hour.csv
python scripts/plot_simulator.py      # writes reports/figures/simulator_baselines_by_hour.png
```

The run takes a few seconds. It checks that staying put costs nothing, and that the calibration gives 2 trips per hour on the train parameters.
