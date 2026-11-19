# 01 — Data

This note describes the raw files, the three cleaning rules, the four compact tables that `python -m taxi.prepare` builds from them, and how the years are split. The raw files in `data/raw/` are never modified. The compact tables go to `data/processed/` (or to `TAXI_DATA`), and the simulator ([02](02-simulator.md)), the training ([03](03-model.md)) and the map read only them.

## Raw files

All files are downloaded by `python -m taxi.download` from the TLC public site. The script skips files already present, except the monthly report, which it fetches again every time because the TLC adds a month to it every month.

| File | Content | Count | Used for |
|---|---|---|---|
| `yellow_tripdata_YYYY-MM.parquet` | One row per yellow-taxi trip | 57 monthly files, 2022-01 to 2026-09, 201,438,045 rows | Demand, flows, trip durations |
| `green_tripdata_YYYY-MM.parquet` | One row per green-taxi trip | 57 monthly files, 2022-01 to 2026-09, 3,262,845 rows | Same, for green taxis |
| `taxi_zone_lookup.csv` | Zone ID, borough, zone name | 265 rows | Reference only (the code reads names and boroughs from the shapefile) |
| `taxi_zones.zip` | Shapefile of the zones (NY State Plane, feet) | 263 zones with an ID in 1-263 | Zone centroids (for straight-line distances) and outlines (for the map) |
| `tlc_monthly_report.csv` | TLC industry report: per licence class and month, vehicles per day, hours per vehicle, trips per day, minutes per trip | Yellow and green rows from 2022-01 to 2026-07 (55 months each) | Fleet size and real occupancy |

Only four columns of a trip file are read: pickup time, dropoff time, pickup zone (`PULocationID`), dropoff zone (`DOLocationID`). Yellow files name the times `tpep_*`, green files `lpep_*`.

Total: **204,700,890 trips** in the 114 trip files (counted from the parquet metadata).

## Cleaning rules

The rules are in `read_month` (`taxi/prepare.py`). A trip is kept only if it passes all three. Counts below were computed on 2026-11-19 by running the same tests on the raw files. Each rule is counted on its own, so a trip that fails two rules appears in two rows.

| Rule (code) | Yellow | Green | Total | Share of all trips | Decision | Reason |
|---|---|---|---|---|---|---|
| Pickup and dropoff zone in 1-263 (`pu.between(1, N_ZONES) & do.between(1, N_ZONES)`) | 2,425,979 | 47,661 | 2,473,640 | 1.21 % | **Remove** | Zone 264 is "Unknown" and 265 is "Outside of NYC" in the lookup: the trip cannot be placed on the map. Zone 1 (Newark Airport) is kept, unlike in the archived project, because it has a shape and real trips. |
| Duration 1-180 minutes (`dur.between(1, 180)`) | 3,482,464 | 120,051 | 3,602,515 | 1.76 % | **Remove** | The trip durations feed the simulator directly (a served client keeps the taxi busy for that time). Under 1 minute (3,448,918 trips, including dropoff before pickup) is a meter error or a cancelled trip; over 3 hours (153,597 trips) is almost always a meter left running. No missing time was found (0 rows). |
| Pickup inside the month of the file | 2,996 | 875 | 3,871 | 0.002 % | **Remove** | A file holds one month. A pickup outside it is a bad timestamp and would put the trip on a wrong date. |
| **Kept** (all three) | **195,783,744** | **3,118,535** | **198,902,279** | **97.2 %** | | Matches the total printed by `python -m taxi.prepare` and the sum of `n` in both compact tables. |

5,798,611 trips are removed in total.

### What is not filtered, and why

Fare, distance, payment type, passenger count and every other column are not read at all. The project measures time with and without a client ([03](03-model.md)), not income. A trip with a zero or negative fare is still a client a taxi picked up and carried, so it counts as demand and as busy time. This differs from the archived project, which used fares and distances and blanked the bad ones.

The 1-minute and 180-minute limits are choices of this project, not TLC rules. Reason for the exact values: to be confirmed.

## Compact tables

Written by `taxi/prepare.py` to `data/processed/`. Type 0 = yellow, 1 = green. Zones are 1-263 in the tables (the simulator uses 0-262 internally).

| Table | Key | Values | Rows | Size | Read by |
|---|---|---|---|---|---|
| `demand.parquet` | type, date, hour, zone (pickup zone) | `n` = pickups | 6,000,075 | 11.6 MB | Client arrivals in the simulator; the policy's forecast (train years); the map heatmap |
| `od.parquet` | type, year, daytype, hour, pu, do | `n` = trips, `dur_sum` = summed duration in minutes | 4,556,268 | 22.8 MB | Destination of each client, trip durations, travel times for empty drives |
| `zones.npz` | zone index 0-262 | `cx`, `cy` (area-weighted centroid, feet), `borough`, `borough_names`, `name`, `ring_xy`, `ring_offsets`, `ring_zone` (354 outline rings, about 60 points each) | 263 zones | 0.14 MB | Distances, map |
| `fleet.csv` | type, year, month | `vehicles_per_day`, `hours_per_vehicle`, `trips_per_day`, `minutes_per_trip`, `on_road`, `occupancy` | 110 (55 months × 2 types) | 7 KB | Fleet size in the simulator |

The four tables total about 34.6 MB. They are what `kaggle/build_dataset.py` packs, with the `taxi/` package, into the zip uploaded to Kaggle.

- `daytype` is 0 for Monday-Friday and 1 for Saturday-Sunday. Public holidays are not marked.
- `hour` is the hour of the pickup. A trip is attached to the hour and date it started.
- `od` keeps the year so that each split ([below](#split)) uses only its own flows and durations.

### Fleet table

The TLC report gives, per month, vehicles per day and average hours per vehicle per day. `fleet()` turns them into two numbers:

- **On the road** = vehicles per day × hours per vehicle / 24: the mean number of taxis on duty at any moment.
- **Real occupancy** = trips per day × minutes per trip / 60 / (vehicles per day × hours per vehicle): the share of on-duty time with a client on board.

Yearly means of the monthly values (2026 = January to July, the months published when the report was downloaded):

| Year | Yellow on the road | Green on the road | Yellow occupancy | Green occupancy |
|---|---|---|---|---|
| 2022 | 2,235 | 74 | 0.53 | 0.35 |
| 2023 | 2,427 | 71 | 0.49 | 0.32 |
| 2024 | 2,699 | 60 | 0.47 | 0.31 |
| 2025 | 3,132 | 53 | 0.48 | 0.32 |
| 2026 | 2,995 | 45 | 0.47 | 0.34 |

So in reality a yellow taxi on duty is without a client about half of the time (empty share about 0.52 in 2025-2026). This is the reference the simulator is compared with in [02](02-simulator.md). The green fleet is small (under 100 taxis on the road against about 3,000 yellow), so fleet-wide numbers are dominated by yellow.

## Split

Chronological, by calendar year (`YEARS` in `taxi/config.py`).

| Split | Years | Days | Used for |
|---|---|---|---|
| Train | 2022-2023 | 730 | Simulated training days of the DQN; the demand forecast the policies see (mean pickups per type, weekday, hour and zone); travel times for empty drives |
| Validation | 2024 | 366 | Choosing which saved model to keep (lowest empty share on 8 fixed days) |
| Test | 2025-2026 (to September) | 638 | Final comparison of the DQN with the three baselines, once |

Inside a split, the simulator uses that split's own observed pickups (which clients appear) and flows (where they go and how long the trip lasts). Everything a policy sees as a forecast, and the empty-drive travel times, come from the train years only, so nothing of the evaluated period enters a decision.

The archived project used train 2022-2024 and test 2025-2026. 2024 was moved to a validation year so that the model can be chosen without touching the test years. Cost: two years of training data instead of three.

## Related notes

- [02 — Simulator](02-simulator.md): how the tables are used to simulate the fleet.
- [03 — Model](03-model.md): the learning problem and the split in use.
- [00 — Journal](00-journal.md): decisions and dates.
