# 01 — Data cleaning

This document lists every rule applied to the raw yellow-taxi trip files before aggregation, why it exists, and how many rows it removes. The raw files in `data/raw/` are never modified: all cleaning happens in the aggregation script, which writes to `data/processed/`.

Counts below come from the 57 monthly yellow files (January 2022 to September 2026), **201,438,045 rows in total**.

## Zones removed

Zone IDs come from `taxi_zone_lookup.csv` (265 rows, see [the README](../../README.md)).

| Zone ID | Name | Rows (pickups) | Decision | Why |
|---|---|---|---|---|
| 264 | Unknown | 1,077,550 (0.53 %) | **Remove** | No location at all. The trip cannot be placed on the map, so it cannot be used for demand by zone or for repositioning. |
| 265 | Outside of NYC | 178,125 (0.09 %) | **Remove** | The pickup happened outside the city. The taxi cannot be repositioned there from inside the simulated area. |
| 1 | Newark Airport (EWR) | 31,661 (0.02 %) | **Remove** | Outside the city limits. The simulator covers the city, so a taxi cannot be repositioned there. |

The remaining 262 zones are kept. Together the three removed zones are about 0.6 % of pickups (1,287,336 rows), so the volume loss is small. The reason to remove them is that they have no meaning for repositioning inside the city.

## Rows removed by trip-level rules

These rules work on individual trips. They are applied in the order shown, and each count excludes the rows removed by the rules above it. Shares are relative to the 201,438,045 raw rows. The counts are the ones printed by `scripts/build_aggregates.py`.

| Rule | Rows affected | Share | Decision | Why |
|---|---|---|---|---|
| Pickup timestamp outside the file's month | 2,996 | 0.001 % | **Remove** | The file is supposed to contain one month. A pickup outside that month is a bad timestamp, and it would put the trip in the wrong time slot. |
| Pickup zone 1, 264 or 265 | 1,287,274 | 0.64 % | **Remove** | See the zone table above. |
| Dropoff time ≤ pickup time (duration ≤ 0) | 1,004,299 | 0.50 % | **Remove** | A trip cannot end before it starts. Typically a meter error. |
| Trip distance ≤ 0 | 4,395,689 | 2.18 % | **Keep the row; set distance to empty** | The pickup and dropoff zones are still evidence of demand. Only the distance is unreliable. |
| Fare amount ≤ 0 | 4,451,587 | 2.21 % | **Keep the row; set fare to empty** | Negative or zero fares are usually refunds, voided or disputed trips. They are not income, but the pickup still shows demand. |

The first three rows, which are the removals, total 2,294,569 rows. That leaves **199,143,476 trips** (201,438,045 − 2,294,569) in the aggregated table.

### Decision: zero or negative distance and fare

Rows with a zero or negative distance or fare are **kept for demand**, because a registered pickup at a zone is still evidence that a taxi was requested there. Removing them would under-count demand, and they are about 2 % of rows.

Their distance and fare are **set to empty** (missing), not to zero, so that they cannot be counted as income or as a zero-cost trip by mistake. Pickup and dropoff zones and times are kept.

## What is not removed

- **Rows with a missing pickup zone or timestamp:** there are none in the yellow files (checked).
- **Outliers in fare or distance** (very high values): not removed yet. They will be checked once the aggregated table exists, because a high value can be real (airport trips).
