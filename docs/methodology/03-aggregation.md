# 03 — Aggregation

This step turns the cleaned trips into a demand table: one row per pickup date, hour, weekday and pickup zone, with the number of trips and the sums needed to compute averages. It is built by `scripts/build_aggregates.py` and written to `data/processed/yellow_demand_hourly.parquet` (not versioned). The cleaning rules applied first are in [01-data-cleaning](01-data-cleaning.md); the columns kept are in [02-features](02-features.md).

## Why this granularity

The policy decides where a taxi should go, given the time and the demand in each zone. It does not need single trips: it needs to know how many pickups a zone gets in a given hour. One row per trip would hold 199 million rows of which the model uses only the counts. One row per date × hour × zone keeps all the information the model needs, in about 5 million rows.

## What one row means

| Column | Meaning |
|---|---|
| `pickup_date` | Calendar date of the pickup, taken from `tpep_pickup_datetime` as stored in the TLC file. |
| `hour` | Hour of the pickup, 0 to 23. |
| `weekday` | Day of the week, 0 = Monday to 6 = Sunday. |
| `pu_zone` | TLC zone ID of the pickup, from `taxi_zone_lookup.csv`. |
| `trips` | Number of trips picked up in this slot and zone. |
| `fare_sum` | Sum of `fare_amount` over the trips in the slot, ignoring empty fares. |
| `fare_n` | Number of trips that have a fare. `fare_sum / fare_n` is the average fare. |
| `distance_sum` | Sum of `trip_distance` over the trips, ignoring empty distances. |
| `distance_n` | Number of trips that have a distance. `distance_sum / distance_n` is the average distance. |
| `duration_sum` | Sum of trip duration in seconds (dropoff time minus pickup time), ignoring empty durations. |
| `duration_n` | Number of trips that have a duration. `duration_sum / duration_n` is the average duration. |
| `year` | Year of `pickup_date`. |
| `split` | `train` for 2022 to 2024, `test` for 2025 and 2026. |

Keeping the counts `fare_n`, `distance_n` and `duration_n` next to the sums matters: a slot where some trips have no fare must not be averaged as if every trip had one.

## Rules

| Rule | Decision | Why |
|---|---|---|
| Group by date, hour, weekday and pickup zone | **Apply** | This is the granularity chosen above. |
| Sum `trips` as a count of rows | **Apply** | Demand is the number of pickups. |
| Empty distance and fare are excluded from their sums and counts | **Apply** | Zero or negative values were blanked in the cleaning step; see [01-data-cleaning](01-data-cleaning.md). |
| Empty duration is excluded from its sum and count | **Apply** | Durations above 3 hours were blanked in the cleaning step. Durations of 0 or less never reach the table: those trips are removed. |
| Train/test split by year: 2022 to 2024 train, 2025 and 2026 test | **Apply** | The test period is later than the training period, so the model is never evaluated on data it has seen. This is the split the work plan asks for. |
| Dropoff zone kept in a second table of flows | **Apply** | The simulator needs to know where a taxi ends up. The demand table stays pickup-only; the flows table adds the dropoff zone. See below. |

## Verified figures

These come from the processed file, checked with a read-only query.

| Check | Value |
|---|---|
| Rows in the table | 5,151,644 |
| Sum of `trips` | 199,143,476 (equal to the trips kept by the cleaning step) |
| Duplicate keys (date, hour, weekday, zone) | 0 |
| Distinct dates | 1,734, from 2022-01-01 to 2026-09-30, with no gap |
| Hours | 0 to 23 |
| Weekdays | 0 to 6 |
| Distinct pickup zones | 260 |
| Slots with no fare at all (`fare_n` = 0) | 33,859 |
| Trips with a duration (`duration_n`) | 199,005,846: the kept trips minus the 137,630 whose duration was blanked |
| Mean trip duration (`duration_sum / duration_n`) | 16.7 minutes |
| Slots with no duration at all (`duration_n` = 0) | 2,030 |

Trips per split:

| Year | Split | Rows | Trips |
|---|---|---|---|
| 2022 | train | 849,861 | 39,063,735 |
| 2023 | train | 866,501 | 37,904,468 |
| 2024 | train | 1,042,512 | 41,004,788 |
| 2025 | test | 1,411,252 | 48,067,726 |
| 2026 | test | 981,518 | 33,102,759 |

2026 covers January to September only, so its totals are lower than the full years. Compare averages per day, not totals, when looking at it.

## Sanity check

The script asserts, for both tables, that the sum of `trips` equals the rows read minus those removed by the first three rules. It also asserts that `duration_n` is the same in both tables and equals the kept trips minus the blanked durations. If an assertion fails, the script stops and writes nothing. This catches a row that is counted twice, or lost in a join or a filter.

## Second table: flows (pickup zone → dropoff zone)

[02-features](02-features.md) keeps `DOLocationID` because the simulator needs to know where a taxi ends up. It is stored in a separate table, `data/processed/yellow_flows_hourly.parquet`, built by the same script from the same cleaned trips:

| Column | Meaning |
|---|---|
| `pickup_date`, `hour`, `weekday` | Same meaning as in the demand table. |
| `pu_zone` | TLC zone ID of the pickup. |
| `do_zone` | TLC zone ID of the dropoff. Set to -1 when the dropoff is in an excluded zone (Newark, Unknown, Outside of NYC), so the trip still counts as demand. |
| `trips` | Number of trips with this pickup zone, dropoff zone and slot. |
| `duration_sum`, `duration_n` | Sum of trip duration in seconds, and number of trips that have a duration. `duration_sum / duration_n` is the average travel time of the pair at this slot. |
| `year`, `split` | As in the demand table. |

The demand table is not changed. Its `trips` equal the sum of the flows over `do_zone` (checked after the build, not by the script).

The flows table is written month by month, because the key includes the date and months never overlap. This avoids holding about 76 million rows in memory. It is written to a temporary file and moved into place only after the checks pass.

Why a separate table: the flows table is about 15 times larger than the demand table (one row per slot and pickup–dropoff pair, not per slot and pickup zone), so the simulator reads it only when it needs destinations.

## Verified figures (flows)

| Check | Value |
|---|---|
| Rows in the flows table | 75,884,315 |
| Sum of `trips` | 199,143,476 (equal to the demand table and to the trips kept by cleaning) |
| Duplicate keys (date, hour, weekday, pickup zone, dropoff zone) | 0 |
| Distinct dropoff zones (including -1) | 261 |
| Trips with dropoff set to -1 | 1,584,276 |
| Trips per split | train 117,972,991; test 81,170,485 |
| Trips with a duration (`duration_n`) | 199,005,846, equal to the demand table |

Consistency: summing the flows over `do_zone` gave the demand table's `trips` for every (date, hour, weekday, pickup zone) key, checked on the previous build of the tables. The current build checks the totals of `trips` and `duration_n` for both tables, which the script asserts, but the per-key check was not run again.
