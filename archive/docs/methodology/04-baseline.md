# 04 — Baselines

A baseline is a simple rule that the later policy must beat. This note covers the two baselines of the README, computed by `scripts/baselines.py`:

- **B1, highest-demand zone**: go where the most trips start, net of the cost of getting there.
- **B2, stay-put**: never move.

Both are measured with the same data and in the same unit, **expected net USD per trip**, separately for each year from 2022 to 2026. The zone choice and the fares come from 2022-2024 only, so 2022-2024 are in-sample and 2025-2026 are the test period.

The inputs are the demand table ([03-aggregation](03-aggregation.md)) and the zone-pair distances built by `scripts/zone_pair_distance.py`, described below.

## Common definitions

| Term | Definition |
|---|---|
| Slot | One weekday (0 = Monday) and one hour of pickup. 168 slots. |
| Demand | Trips per day that start in a zone at a slot, averaged over the days of the period. |
| Fare | Average fare of trips starting in a zone at a slot, `fare_sum / fare_n`, over 2022-2024. Slots with no fare use the overall training average. |
| Origin | Where the taxi is before the decision. Not observed, so it is drawn from the pickup share of the slot in the year being evaluated. |
| Empty-travel cost | 8 USD per 100 km, a team assumption. Written as `COST_PER_KM = 8 / 100` in the script. The simulator now uses 12.5 USD per 100 km (note 08); this script and its results were not changed. |

## Distances between zones

Empty trips are not observed in the TLC data, so the distance between two zones is estimated from the **loaded trips** between them:

- `scripts/zone_pair_distance.py` averages `trip_distance` for each (pickup zone, dropoff zone) pair over 2022-2024. It writes `data/processed/zone_pair_distance.parquet`: 52,932 pairs over 260 zones.
- Zero or negative distances are ignored, as in the cleaning step.
- Trips with a pickup or dropoff in an excluded zone (Newark, Unknown, Outside of NYC) are ignored.
- **TLC `trip_distance` is in miles.** It is converted to km (× 1.609344) before the cost is applied. Without this, the cost would be understated by about 40 %.
- Distance from a zone to itself is 0.
- A pair with no trip in 2022-2024 has no distance. Such pairs carry 0.01 % of the origin weight on average, and they are left out of the cost, with the rest renormalised.

**Limit.** A loaded trip is not the same as an empty repositioning trip. A taxi driving empty may take a different route, and distances between zones of different sizes are rough. This is a proxy, to be replaced by a measured distance if one becomes available.

## B1: highest-demand zone

**Choice.** For each slot, the zone with the most trips per day in 2022-2024. The choice uses training data only. It does **not** include the travel cost: this is the rule as the README defines it, and the cost is applied at evaluation.

**Value.**

- Income: fare of the chosen zone at that slot.
- Cost: the expected cost of travelling from the origin to the chosen zone, averaged over the origin distribution. Zero if the origin is the chosen zone.
- `net_b1 = fare_chosen − cost`.

## B2: stay-put

**Value.** The taxi stays in its origin zone, so there is no travel cost. Its expected income is the origin-weighted average of the fares.

- `net_b2 = Σ_i p_i × fare_i`, where `p_i` is the pickup share of zone `i` at the slot, in the year evaluated.

## Output

- `reports/baseline_comparison_by_slot.csv`: one row per year and slot, with the chosen zone, its fare, the travel cost, `net_b1`, `net_b2`, and the share of origin weight with unknown distance.
- `reports/figures/baselines_comparison_by_year.png`: one panel per year (2022 to 2026), the two baselines averaged over weekdays, per hour. 2022-2024 are marked in-sample, 2025-2026 test.

## Results by year

Mean over the 168 slots, in USD per trip.

| Year | Period | Mean net B1 | Mean net B2 | B1 − B2 | Slots where B1 > B2 |
|---|---|---|---|---|---|
| 2022 | in-sample | 28.25 | 18.84 | 9.41 | 38.1 % |
| 2023 | in-sample | 28.28 | 19.29 | 8.99 | 38.1 % |
| 2024 | in-sample | 28.20 | 19.30 | 8.90 | 38.1 % |
| 2025 | test | 27.99 | 19.63 | 8.36 | 38.1 % |
| 2026 | test | 27.96 | 19.32 | 8.64 | 38.1 % |

The two baselines are far apart in every year, and the picture is the same from one year to the next. The share of slots where B1 wins is the same every year because the chosen zone and the fares are fixed from 2022-2024: only the origin shares change between years, and they do not move enough to flip any slot.

**Reading.** The mean difference hides a split across the day, visible in every year:

- **Night and late afternoon (0 to 8 h, 15 to 23 h)**: B1 is ahead. The chosen zone is often an airport (zone 132, JFK Airport, near midnight), where fares are high.
- **Mid-morning and early afternoon (9 to 14 h)**: B2 is ahead. B1 pays the travel cost to reach a zone with lower fares.

The B1 advantage comes mainly from **fare level**, not from more pickups. A taxi that goes to an airport gets a long, expensive trip, but it also competes with many taxis there.

## What the comparison does not measure

- **Competition.** A zone's pickups are shared among all taxis there. The value of a zone is therefore an upper bound for one taxi.
- **Waiting time and driving time.** The values are per trip: the time spent driving to the zone and waiting there is not counted. This favours B1 in the figures. The simulator ([05-simulator](05-simulator.md)) counts it and compares income per hour; there B1 and B2 are almost equal on train and B2 is clearly ahead on test.
- **Dispatch frequency.** The values are per trip. A taxi that moves once and drives the rest of the slot is not represented.
- **Choice of zone with the cost.** B1 is chosen without the cost, so it may not be the best zone once the cost is included. The policy (step 4 of the work plan) is expected to do this.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Choose the zone on 2022-2024 only | **Apply** | No test data in the choice, to avoid leakage. |
| Use fares of 2022-2024 for the value | **Apply** | Same reason. |
| Origin drawn from the pickup share of the year evaluated | **Apply** | The only observable proxy for where taxis are. |
| Convert TLC miles to km | **Apply** | `trip_distance` is in miles, the cost is per km. |
| Distance from loaded trips between zones | **Apply, as a proxy** | Empty trips are not observed. See limit above. |
| Cost 8 USD per 100 km | **Apply** | Team decision (price revised from 6 USD per 100 km). |
| Ignore waiting time and competition | **Apply, for now** | Simple first comparison; the simulator will add them. |
