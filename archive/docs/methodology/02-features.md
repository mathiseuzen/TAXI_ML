# 02 — Features: what we keep and what we drop

The raw yellow files have 19 to 21 columns depending on the month (see [the cleaning notes](01-data-cleaning.md)). Only the columns that serve the project are kept. The list below gives the reason for each decision.

## Kept

| Column | Used for | Why |
|---|---|---|
| `tpep_pickup_datetime` | Time slot (date, hour, weekday) | Demand changes with time of day and day of week. This is the main time variable. |
| `PULocationID` | Pickup zone | Where demand appears. The core of the model. |
| `DOLocationID` | Dropoff zone | Where the taxi ends up. Needed to model the effect of a move, and to know where the next trip starts from. |
| `tpep_dropoff_datetime` | Trip duration | Used to remove impossible trips (duration ≤ 0), and to compute the trip duration in seconds. The duration is summed per slot and per pickup–dropoff pair in the aggregation, so the simulator can estimate travel times. Set to empty when above 3 hours (see [01-data-cleaning](01-data-cleaning.md)). |
| `trip_distance` | Travel cost later | The basis for a travel-cost assumption in the simulator. Set to empty when zero or negative (see [01-data-cleaning](01-data-cleaning.md)). |
| `fare_amount` | Reward (income) | The metered fare. Used as the income of a trip. Preferred to `total_amount` because `total_amount` includes tips and surcharges, which the simulator does not model. Set to empty when zero or negative. |

## Dropped

| Column | Why it is dropped |
|---|---|
| `VendorID` | Identifies the technology provider. It does not describe demand, and the codes changed over time. |
| `passenger_count` | Not needed for demand by zone. Often missing or wrong (for example, zero passengers). It may return later for a fare model. |
| `RatecodeID` | Describes the fare type (standard, JFK, Newark, negotiated). It is related to airports, which are already identified by zone. Dropped to keep the first version simple. |
| `store_and_fwd_flag` | A technical flag about data transmission. It does not describe the trip. |
| `payment_type` | Payment method. It does not affect where a taxi is needed. |
| `extra`, `mta_tax`, `tolls_amount`, `improvement_surcharge`, `congestion_surcharge`, `airport_fee`, `Airport_fee`, `cbd_congestion_fee` | Surcharges and fees added on top of the fare. The simulator uses `fare_amount` for income, so these are dropped. |
| `tip_amount` | Tips are paid by the rider and are not a fixed part of the fare. Dropped to keep the reward comparable across trips. |
| `request_source` | Only present in the latest files. It is not consistent across months, and it does not describe demand. |

## Notes on the column names

- The names change between files: `Airport_fee` (2026) and `airport_fee` (2022). This does not matter because these columns are dropped.
- Types change too: zone IDs are `int32` in some files and `int64` in others. The script must convert them to the same type before combining the months.
- Green taxis use `lpep_pickup_datetime` and `lpep_dropoff_datetime` instead of the `tpep_` names. They are not used in the first version.

## Features we will build later (not raw columns)

These are computed from the kept columns during aggregation:

- **Hour of day**, **day of week**, **month** and **year** from the pickup time.
- **Weekend** and **rush hour** flags, derived from the above.
- **Historical demand** per zone and time slot, used as the state of the policy.
