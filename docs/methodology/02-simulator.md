# 02 — Fleet simulator

This note describes `taxi/sim.py`: a minute-by-minute simulation of one day of the NYC yellow and green fleets at their real size, with clients drawn from the observed pickups. It is the environment the DQN is trained in and the place where every policy is evaluated ([03](03-model.md)). It reads only the compact tables of [01](01-data.md). It outputs, per type and hour, taxi-minutes with a client (busy), taxi-minutes without one (empty), clients arrived and served, waiting time and number of moves (class `Result`).

## One simulated day

A day runs from minute -60 to minute 1439. The first 60 minutes are a warm-up (`WARMUP`) that uses hour 23 of the same date and is not measured: it lets taxis spread before midnight. The day is drawn from one split (`City("train" | "val" | "test")`).

Each minute (`FleetSim.step`), in this order:

| Step | What happens |
|---|---|
| 1. Tasks end | A taxi that reaches its client starts the trip. A trip or an empty drive that ends leaves the taxi idle in its new zone, with a decision due now. |
| 2. On / off duty | The number of on-duty taxis of each colour is set to the fleet profile for that weekday and hour (below). Extra taxis go off duty at random among the idle ones (a busy taxi finishes its trip first). Missing taxis come on duty in zones drawn in proportion to that date and hour's pickups. |
| 3. New clients | In each zone and colour, the number of new clients is Poisson with mean (observed pickups of that date, hour, zone and colour) / 60. Each client gets a destination drawn from the observed flows of the split for that colour, daytype, hour and pickup zone. These draws use their own random generator (`drng`), so with the same seed every policy meets exactly the same clients. |
| 4. Matching | Waiting clients, oldest first, are given an idle taxi of their colour: first in their own zone, then ring by ring in the 8 nearest zones (`K_MATCH`), but only from zones within `MATCH_RADIUS` = 10 minutes of the client. Inside a zone, taxis are taken in random order. A client not matched after `PATIENCE` = 10 minutes is lost; lost clients are counted per zone with a 30-minute exponential decay (`sim.lost`, a feature of the policy). |
| 5. Decisions | Idle taxis whose decision is due call the policy, in `DECISION_CHUNKS` = 4 groups in random order: each group sees the moves of the groups before it, so the taxis of one zone do not all pick the same move. Action 0 = stay; the next decision is then in `DECIDE_EVERY` = 10 minutes. Action k = drive empty to the k-th nearest zone (`K` = 8); the taxi decides again when it arrives. Run 1 was simulated before the groups existed (one call per minute). |

After the five steps, every on-duty taxi adds one minute to busy or to empty (below).

A taxi that is driving empty to a zone cannot be matched on the way and cannot change its mind: only idle taxis are matched or decide.

### Busy and empty

| Taxi state | Counted as | In `drive_share` |
|---|---|---|
| `BUSY`: client on board | busy | no |
| `IDLE`: waiting in a zone | empty | no |
| `PICKUP`: driving to a matched client | empty | yes |
| `MOVE`: driving empty to another zone | empty | yes |
| `OFF`: off duty | not counted | no |

**Empty share** = empty minutes / (busy + empty minutes). It is the objective ([03](03-model.md)). It matches the TLC definition of occupancy, which counts only time with a client on board ([01](01-data.md#fleet-table)), so the two can be compared: simulated empty share against 1 − real occupancy.

**Served share** = clients matched / clients arrived. The wait of a served client counts from arrival to pickup, including the drive of the taxi to the client.

## Travel times and trip durations

| Quantity | Rule | Source | Status |
|---|---|---|---|
| Trip duration of a served client | Mean duration of the observed trips of that colour, daytype, hour, pickup zone and dropoff zone, in the split, multiplied by a lognormal noise of mean 1 and sigma `DUR_SIGMA` = 0.3; at least 1 minute | `od.parquet`, split years | Mean: data. Noise shape and 0.3: assumption, not tuned |
| Empty drive between two zones, by hour (`TT`) | Mean duration of observed loaded trips between the two zones at that hour, both colours and daytypes pooled, when the pair has at least 3 trips | `od.parquet`, train years only | Data, used as a proxy: empty drives are not observed |
| Same, pair with fewer than 3 trips | Straight-line distance between zone centroids / median straight-line speed of that hour (over the observed pairs) + 2 minutes | Centroids from `zones.npz` | Assumption (the +2 minutes and the 3-trip threshold) |
| Pickup in the taxi's own zone | `PICKUP_SAME_ZONE` = 3 minutes | none | Assumption |
| Any drive | At least 1 minute | | |

"Nearest zones" for moves and for matching are sorted by `TT` averaged over the 24 hours. The same list is used at every hour; the radius test of matching and the `MAX_MOVE` test of moves use the travel time of the current hour.

## Fleet size and profile

The fleet size comes from the TLC monthly report ([01](01-data.md#fleet-table)):

    on duty (colour, year, weekday, hour) = level (colour, year) × SHAPE (colour, weekday, hour)

- **level** = yearly mean of "on the road" (for example 3,132 yellow taxis in 2025). A year after the last report would use the last reported year; this does not happen with the current data (the report covers 2022 to July 2026).
- **SHAPE** gives the variation over the week. The report has no hourly figure, so it is built from the demand: for each weekday and hour, the number of taxis carrying a client = Σ over zones of (expected pickups per hour × mean trip duration out of the zone) / 60. This curve is divided by its weekly mean, then mixed with a flat line:

      SHAPE = SHAPE_MIX × (occupied-taxi curve / its mean) + (1 − SHAPE_MIX),  SHAPE_MIX = 0.5

  The weekly mean of SHAPE is 1, so the mean fleet on duty equals the TLC level. On the test split, SHAPE goes from 0.52 to 1.47 (yellow) and to 1.58 (green).

**The SHAPE_MIX assumption.** With 0, the fleet would be the same at 4 am as at 6 pm. With 1, the fleet would follow the occupied taxis exactly, so the empty share would be the same at every hour. 0.5 is halfway; it is not measured and not tuned. Reason for 0.5: to be confirmed. It sets how many taxis wait at night, so it moves the empty share directly.

The simulator allocates 1.1 × the peak of the profile + 5 taxis of each colour, all off duty at the start (5,157 taxis in total for 2025-01-11). On that Saturday, the yellow fleet made 72,527 taxi-hours on duty, a mean of about 3,022 taxis.

## Green taxis

`ALLOWED` marks, for green taxis, the zones with at least 0.5 green pickups per day on average over the train years: 137 of the 263 zones. The code comment says these are the zones outside the Manhattan core and the airports, where green taxis may pick up street hails.

- A green taxi is never offered a move to a zone outside `ALLOWED`.
- Green clients appear only where that date has green pickups, so in practice inside or near `ALLOWED`.
- Matching does not test `ALLOWED`: a green taxi in any zone within 10 minutes can be sent to a green client. A green taxi dropped in a zone outside `ALLOWED` may stay there (staying is always allowed).
- Yellow taxis have no zone restriction.

## Constants

| Name | Value | Meaning | Status |
|---|---|---|---|
| step | 1 minute | Time step | Choice |
| `WARMUP` | 60 min | Simulated before midnight, not measured | Choice, not tuned |
| `K` | 8 | Zones a taxi can move to (its 8 nearest) | Assumption, not tuned |
| `MAX_MOVE` | 20 min | A move longer than this is not offered | Assumption, not tuned |
| `DECIDE_EVERY` | 10 min | Time between two decisions of a taxi that stays | Assumption, not tuned |
| `DECISION_CHUNKS` | 4 | Groups in which the taxis deciding in the same minute decide | Choice, not tuned |
| `K_MATCH` | 8 | Zones searched around a client, in addition to its own | Assumption, not tuned |
| `MATCH_RADIUS` | 10 min | Furthest a taxi is sent to a client | Assumption, not tuned |
| `PATIENCE` | 10 min | Time a client waits before being lost | Assumption, not tuned |
| `PICKUP_SAME_ZONE` | 3 min | Drive to a client in the taxi's own zone | Assumption |
| `DUR_SIGMA` | 0.3 | Lognormal spread of trip durations | Assumption, not tuned |
| `SHAPE_MIX` | 0.5 | Share of the fleet profile that follows occupied taxis | Assumption, not tuned |
| fallback speed | median straight-line speed of the hour, + 2 min | Empty drives between rarely-travelled pairs | Data (speed) + assumption (+2 min) |
| min trips per pair for `TT` | 3 | Below this, the fallback speed is used | Assumption |
| green zone threshold | 0.5 pickups per day | Zones open to green moves | Assumption, on train-year data |
| fleet level | TLC report, yearly mean | Mean on-duty taxis | Data |
| demand | observed pickups of the date and hour | Poisson mean of client arrivals | Data |
| destinations | observed flows of the split | Where a client goes | Data |
| recent-pickup and lost-client memory | exponential decay, 30 min | Features `recent` and `lost` seen by the policy | Choice, not tuned |
| inbound horizon | 15 min | Taxis "about to free up" in a zone (feature and B2) | Choice, not tuned |

None of the constants was tuned to match the real empty share.

## Calibration check

The simulator has no fitted parameter. The check is whether the simple rules ([03](03-model.md#baselines)) give an empty share near the real one (1 − occupancy, about 0.52 for yellow in 2025-2026, [01](01-data.md#fleet-table)) and serve most clients (in reality, every observed trip was by definition served).

Yellow fleet, rechecked on 2026-11-19 with the code as it is:

| Policy | 2025-01-11, seed 0: empty | served | 4 test days (`evaluate --split test --days 4`): empty | served |
|---|---|---|---|---|
| B0 stay | 0.742 | 0.596 | 0.641 | 0.776 |
| B1 hotspot | 0.620 | 0.900 | 0.597 | 0.883 |
| B2 balance | 0.604 | 0.932 | 0.577 | 0.917 |

The 4 days are the ones `taxi.evaluate` picks with `--days 4` (2025-01-22, 2025-06-29, 2026-03-22, 2026-07-12), seeds 5000 to 5003.

On the 28 test days of run 1 (`eval_test_summary.csv`, yellow): B0 0.632 empty / 0.775 served, B1 0.585 / 0.895, B2 0.568 / 0.921. These were simulated before `DECISION_CHUNKS`; the baselines are run again in the run-3 notebooks.

Reading:

- **B0 is far from reality** (empty 0.64 to 0.74, a quarter to 40 % of clients lost). Taxis that never move pile up where trips end. Real drivers do move, so B0 is a lower bound on behaviour, not a model of it.
- **B2 is close**: about 6 points of empty share above reality on the 4 days, with 92 % of clients served. A fleet that moves towards demand with a simple rule already gets near the real figure.
- The cause of the remaining gap (the assumptions above, or behaviour the rule does not have) has not been investigated.

### Why the archived simulator overstated empty time

The version before 2026-11-19 used 5-minute steps and gave a client only to an idle taxi of the same zone, lost at once otherwise: a taxi one zone away stayed empty while the client next to it was lost, so empty time and lost clients were both too high. Hence the 10-minute patience and the ring-by-ring search above.

## Speed

`City` loads in about 30 seconds (message printed by `taxi.viz`). One simulated day with about 5,000 taxis was reported to take about 2.2 s on a laptop CPU during development. A recheck on 2026-11-19, same laptop, took 6 to 8 s per day for each baseline (the B2 rule and the features cost more than B0). The figure to quote: to be confirmed. Training on Kaggle is slower per day because the network is called and updated every minute (about 15 s per day according to `taxi/train.py`, 10-20 s according to the notebook).

## Open questions

- SHAPE_MIX = 0.5 is the assumption with the most direct effect on the empty share. A sensitivity run (for example 0.25 and 0.75) has not been done.
- Travel times for empty drives are loaded-trip times. Empty drives in reality may be faster (no client to drop) or slower (cruising).
- Clients who arrived during the warm-up and are served after midnight count as served but not as arrived, so the served share is slightly overstated. The size of this effect has not been measured.

## Related notes

- [01 — Data](01-data.md): the tables and the fleet report.
- [03 — Model](03-model.md): policies, training and evaluation.
- [00 — Journal](00-journal.md): decisions.
