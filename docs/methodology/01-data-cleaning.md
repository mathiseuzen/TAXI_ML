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

These rules work on individual trips. Each one is applied independently, so a row can fail more than one, and the counts overlap.

| Rule | Rows affected | Share | Decision | Why |
|---|---|---|---|---|
| Pickup timestamp outside the file's month | 2,996 | 0.001 % | **Remove** | The file is supposed to contain one month. A pickup outside that month is a bad timestamp, and it would put the trip in the wrong time slot. |
| Dropoff time ≤ pickup time (duration ≤ 0) | 1,027,303 | 0.51 % | **Remove** | A trip cannot end before it starts. Typically a meter error. |
| Trip distance ≤ 0 | 4,626,168 | 2.30 % | **Remove for the trip-level dataset** | A zero-distance trip is not a real ride. These rows are also large in number, so the decision needs a check (see below). |
| Fare amount < 0 | 4,385,748 | 2.18 % | **Remove from the reward, keep for demand?** | Negative fares are usually refunds, voided or disputed trips, not rides. See the open question below. |

### Open question: zero distance and negative fares

About 2 % of rows have a zero or negative distance or fare. That is too large to ignore, and too large to remove without thinking.

- For **demand** (the count of pickups per zone and hour), a trip that was registered at a zone is still evidence that a taxi was requested there. Removing it would under-count demand.
- For the **reward** (income), a negative fare is not income. It must not be counted.

Proposed decision: keep these rows in the demand counts, but exclude them from any income calculation. This will be verified on a sample before it is applied to all files.

## What is not removed

- **Rows with a missing pickup zone or timestamp:** there are none in the yellow files (checked).
- **Outliers in fare or distance** (very high values): not removed yet. They will be checked once the aggregated table exists, because a high value can be real (airport trips).
