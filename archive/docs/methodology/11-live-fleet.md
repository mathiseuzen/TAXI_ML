# 11 — Fleet that sees the crowd and learns together

Status: first run, one training run per fleet size.

Note 09 left two problems. The demand scale was calibrated so that a taxi that never moves makes 2 trips per hour, which put the answer into the input. And a taxi could not see the others: its policy only knew an average number of taxis per zone. This note removes the first and fixes the second. The code is in `scripts/fleet.py` (`Live`, `LocalGreedy`, `peak_occupied`, `train_live`) and `scripts/run_fleet_live.py`. Output: `reports/fleet_live_summary.csv`, `fleet_live_training.csv`, `fleet_live_by_hour.csv`, and the table `data/processed/fleet_live_q.npz`.

## What changed

1. **No target of trips per hour.** The demand is the observed pickups (scale 1). Trips per taxi-hour is now a result.
2. **The fleet size is the one free quantity.** It is given as a multiple of the *peak number of occupied taxis*: clients per hour × mean trip time, in the busiest weekday and hour of 2022-2024 (2,320 taxis). No fleet below 1.0 × this can serve the demand. The base case is 1.5 × (3,480 taxis); 1.0 × and 2.0 × are shown. The same number of taxis is used on 2025-2026, where the demand is higher.
3. **Taxis see the crowd.** The state of a taxi is (weekday, hour, zone, crowd bin). The crowd is the number of *other* idle taxis in its zone divided by the clients per hour of that zone, in four bins (edges 0.15, 0.5, 1.5; not tuned). The actions are the same as in note 06: stay, or one of the 8 nearest zones.
4. **All taxis share one Q table and learn while the fleet runs.** When a taxi decides again, its previous decision is updated with the fares earned since and the cost of its empty drive, discounted by 0.70 per hour (note 06). Training is 40 episodes (a 12 h warm-up and one week each) with random actions falling from 30 % to 5 %, on the 2022-2024 parameters only. The 2025-2026 parameters are used for evaluation only.

The train/test split is the one already used (2022-2024 / 2025-2026): the policy never learns from a period later than the one it is tested on.

## Policies compared

- **B2 stay put.**
- **Local greedy**: no learning. Each deciding taxi goes to the zone, among itself and the 8 nearest, with the highest expected fare per idle taxi (counting itself) minus the drive cost. It sees the crowd.
- **Policy learned for one taxi** (note 06), used as is.
- **Live fleet policy**, greedy and with 5 % random actions. The 5 % version was added after the first run showed the greedy policy earning less than the training runs did (14.5 against 12.8 USD/h on 2022-2024, base size). The likely cause is taxis in the same state all choosing the same zone. 5 % is the last value of the training schedule, not a tuned value.

## Results

Net USD per taxi-hour, mean over the day, mean of 3 runs (standard deviation between runs 0.35 or less). Trips per taxi-hour in brackets.

| Fleet size | Parameters | Stay put | Local greedy | One-taxi policy | Live, greedy | Live, 5 % random |
|---|---|---|---|---|---|---|
| 1.0 × (2,320) | 2022-2024 | 5.3 (0.30) | 11.8 (0.72) | 13.1 (0.79) | 17.7 (1.08) | **18.5** (1.13) |
| 1.0 × (2,320) | 2025-2026 | 14.6 (0.72) | 15.8 (0.82) | 18.1 (0.94) | 22.7 (1.19) | **23.7** (1.24) |
| **1.5 × (3,480), base** | 2022-2024 | 4.1 (0.24) | 7.8 (0.48) | 10.0 (0.61) | 12.8 (0.78) | **14.3** (0.88) |
| **1.5 × (3,480), base** | 2025-2026 | 11.1 (0.55) | 11.1 (0.58) | 13.7 (0.72) | 17.1 (0.90) | **18.7** (0.98) |
| 2.0 × (4,640) | 2022-2024 | 3.5 (0.20) | 6.0 (0.37) | 8.1 (0.50) | 9.9 (0.61) | **11.3** (0.69) |
| 2.0 × (4,640) | 2025-2026 | 9.2 (0.46) | 8.3 (0.44) | 11.0 (0.58) | 13.0 (0.68) | **14.9** (0.78) |

- **The live fleet policy is first in every row.** On 2025-2026 it earns 31 to 36 % more than the one-taxi policy, and about 70 % more than staying put at the base size.
- **The ranking holds at all three sizes and on both periods.** The gain over the one-taxi policy does not depend much on the fleet size.
- **Staying put is the worst policy, and it is a weak baseline.** Taxis that never move pile up where trips end, and clients in other zones are lost. A real driver cruises. The gaps to B2 therefore overstate what a driver would gain.
- **Test is higher than train** for every policy because the same number of taxis meets more demand (about 18 % more pickups per hour). The gap between periods is not a difference in behaviour.

## Limits

1. **Absolute levels are low.** Trips per taxi-hour are 0.6 to 1.2, and 14 to 24 USD per hour, below what drivers report. At the base size and 5 % random, about two thirds of the observed pickups are served (0.98 × 3,480 against 5,301 per hour on test, by arithmetic from the table). A client who arrives in a zone with no idle taxi is lost: no taxi from a neighbouring zone can take it, and idle taxis only decide again after a trip or at the next hour. This is a feature of the simulator, and it probably lowers every figure. **Use the table for rankings, not for levels.** Allowing neighbouring zones to serve a client would be the next change to test.
2. **The fleet size is an assumption**, as `alpha` was. It is anchored to the observed demand rather than to a target income, but the choice of 1.5 × is not measured. The ranking does not change between 1.0 × and 2.0 ×.
3. **One training run per size.** The standard deviations in the table are between evaluation runs of one trained table. Another training seed was not tried. The training curve is flat from episode 25 to 40 (about 14.7 USD/h with exploration), not clearly converged.
4. **The crowd bins, the 5 % random rate and 40 episodes were not tuned.** The 5 % was added after seeing results on the train period only for the first run, then evaluated on both.
5. **Taxis deciding in the same 5-minute step see the same crowd** and can still herd; the random actions only reduce it.
6. **Limits of notes 05, 06 and 08 stay**: mean fares and durations, 8 nearest zones, 8 USD per 100 km of empty driving, distances from loaded trips, observed pickups taken as the whole demand.
7. **The mean-field equilibrium of note 09 was not re-run** at scale 1, so it is not in the table.
