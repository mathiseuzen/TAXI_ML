# 09 — Fleet of taxis

Until note 07, each taxi was simulated alone: it never met another taxi, and the competition was a coefficient (`alpha`, see [05-simulator](05-simulator.md)). This note describes a simulator where 1,000 taxis share the demand of each zone, and a policy learned for that fleet. The code is in `scripts/fleet.py` (simulator and learning), `scripts/run_fleet.py` (runs and evaluation) and `scripts/plot_fleet.py` (charts).

## The fleet simulator

Time moves in steps of 5 minutes. A fleet of 1,000 taxis starts spread over the zones in proportion to the pickups of the starting hour, and runs for a warm-up of 12 hours, then for one measured week (7 days).

At each step:

1. **Decisions.** An idle taxi decides when it finishes a trip, and then at each new hour while it has no client. A decision is to stay, or to drive empty to another zone. The drive takes the same time and costs the same as in [05-simulator](05-simulator.md).
2. **Clients.** In each zone, the number of clients arriving in the step is drawn from a Poisson law with mean `scale × pickups per hour × step`. They are given at random to the idle taxis of that zone. A zone with more idle taxis than clients leaves some taxis waiting, and a zone with more clients than taxis loses the extra clients.
3. **Trip.** A taxi that gets a client earns the average fare of the zone at that hour, drives to a destination drawn from the observed flows, and is idle again when the trip ends.

Results are reported per taxi-hour and by hour of day, as before: net income is the fares minus the cost of empty driving.

### The demand scale

`scale` multiplies the zone demand and plays the role of `alpha`: it sets how many clients there are per taxi. It is calibrated, on the 2022-2024 parameters, so that a fleet that never moves makes a given number of trips per taxi-hour (the base case is 2, as for one taxi). Because taxis that never move pile up in zones where more trips end than start (a taxi that has been dropped there waits for a client of that zone), this needs `scale` = 10.1, not about 1. The number of taxis (1,000) and `scale` are not separate quantities: what counts is the number of clients per taxi. `scale` is a calibration, not a measurement.

The same `scale` is used on the 2025-2026 parameters. Demand is higher in those years, so the same fleet has more clients per taxi: a fleet that never moves makes 2.6 trips per hour instead of 2.0 (base case).

## The policy: equilibrium by iteration

The policy is a Q table, as in [06-policy](06-policy.md), for the 9 actions (stay, or one of the 8 nearest zones). It cannot see the other taxis in real time. It is made to take them into account on average, by iterating:

1. Start from the mean number of idle taxis in each zone, weekday and hour when nobody moves.
2. Learn the Q table of one taxi in a city where the client rate of a zone is `scale / (1 + mean idle taxis there)`: a client is shared among the taxis waiting there.
3. Simulate the whole fleet with this policy, measure the new mean numbers of idle taxis, and move halfway (damping 0.5) towards them.
4. Repeat 8 times. The first learning is as long as in note 06 (6,000 decisions per taxi) and the next ones start from the previous table (2,000 decisions).

In the fleet simulation, the policy picks each action with probability proportional to `exp(Q / 3)`, with Q in dollars: taxis in the same state spread over options of similar value. Without this, all of them would go to the same zone. The temperature of 3 USD is an assumption, not tuned. The greedy version of the same table (always the best action) is evaluated too.

## Results

Net USD per taxi-hour, mean over the day, 1,000 taxis, mean of 5 runs. The standard deviation between runs is 0.4 USD per hour at most. **Target** is the trips per hour of a fleet that never moves on the 2022-2024 parameters, which sets `scale`.

### Base case (target 2)

| Parameters | B1 highest-demand zone | B2 stay put | One-taxi policy | Fleet policy, greedy | Fleet policy, equilibrium |
|---|---|---|---|---|---|
| 2022-2024 (in-sample) | 28.2 | 36.9 | 43.6 | 43.5 | 41.3 |
| 2025-2026 (test) | 31.0 | **54.6** | 49.1 | 53.3 | 47.9 |

### By demand level

| Target | Parameters | B2 stay put | Fleet policy, greedy | Fleet policy, equilibrium | One-taxi policy |
|---|---|---|---|---|---|
| 1.0 | 2022-2024 | 17.8 | 37.5 | 34.5 | 31.6 |
| 1.0 | 2025-2026 | 41.4 | 44.7 | 41.0 | 40.5 |
| 1.5 | 2022-2024 | 27.3 | 40.6 | 38.2 | 38.4 |
| 1.5 | 2025-2026 | 48.7 | 49.2 | 44.8 | 45.5 |
| 2.0 | 2022-2024 | 36.9 | 43.5 | 41.3 | 43.6 |
| 2.0 | 2025-2026 | 54.6 | 53.3 | 47.9 | 49.1 |
| 2.5 | 2022-2024 | 46.6 | 47.4 | 44.9 | 48.7 |
| 2.5 | 2025-2026 | 60.2 | 57.6 | 51.9 | 53.6 |

Charts: `reports/figures/fleet_vs_baselines_by_hour.png`, `fleet_distribution.png` and `fleet_summary.png`.

### What the results show

- **The gain of the policy is much smaller in a fleet, and it depends on how many clients there are per taxi.** When a fleet that never moves makes 1 trip per hour (target 1, 2022-2024), the greedy fleet policy earns twice as much (37.5 against 17.8). At 2.5 trips per hour it gains about 2 %. This is the opposite of the one-taxi simulation, where the gain was +16 % on the test parameters.
- **On the 2025-2026 parameters, no policy clearly beats staying put at the base case.** The greedy fleet policy is 2 % below it (53.3 against 54.6), and the equilibrium policy 12 % below. It is ahead only at target 1 (+8 %). The 2025-2026 parameters have more demand per taxi, so these rows behave like the higher targets of the 2022-2024 rows: the pattern "the more clients per taxi, the less moving pays" fits both. This reading is an interpretation. It was not tested by changing only the demand level on one period.
- **B1 collapses** in every case (for example 31.0 against 54.6 on test at the base case): all taxis go to the same zones. At the base case on test, 33 % of the idle taxis wait at JFK Airport, against 4 % of the demand (`fleet_distribution.png`).
- **The policy learned for one taxi herds when it is used in a fleet.** It puts about 10 % of the idle taxis in Midtown Center and 11 % at LaGuardia Airport, against 2.5 to 4 % of the demand. The fleet policies stay much closer to the demand (the greedy one still sends about 5 % to LaGuardia, against 2.6 % of the demand).
- **The equilibrium policy is never better than its own greedy version.** The 3 USD temperature costs income (41.3 against 43.5 on the base case, 2022-2024). The iteration did not add anything over simply taking the greedy table.
- **The iteration reaches a steady income but not a steady repartition.** The fleet income is stable from iteration 3 (about 41 USD per hour at the base case). The mean change in idle taxis per zone falls from 4.0 to 0.86 and stays near 0.9 in all four targets. Whether this is the noise of the simulation or a real remaining imbalance has not been checked.

## Limits

1. **No real-time reaction.** A taxi does not see the others around it. The policy adapts to the average number of other taxis per zone, hour and weekday, not to a crowd that forms on a given day. A policy that reads the live number of idle taxis would be a different and heavier model.
2. **`scale` is a calibration.** The target of 2 trips per hour for a fleet that never moves is a team assumption, as in note 05. The results depend a lot on it (see the table above), and the fleet size and the demand scale cannot be separated.
3. **Same `scale` on both periods.** It is calibrated on 2022-2024 and reused on 2025-2026, so a part of the difference between the two periods is a difference in clients per taxi, not in behaviour.
4. **The discount (0.70 per hour) was chosen for one taxi** in note 06 and not tuned again for the fleet. The temperature (3 USD), the damping (0.5) and the number of iterations (8) are not tuned either.
5. **Mean durations and fares, 5-minute steps, 8 nearest zones.** The simplifications of notes 05 and 06 stay, and times are rounded to the next 5 minutes.
6. **Other assumptions unchanged.** The empty-travel cost (8 USD per 100 km), the distances taken from loaded trips, and the assumption that the observed pickups are the whole demand are the same as before (see [08-parameters](08-parameters.md)).

## Reading the result

Moving taxis between zones pays much less in a fleet than for a single taxi, and the benefit falls to nothing when each taxi already has enough clients. The learned policy is useful mainly when the fleet is large compared with the demand. In the one-taxi simulation this effect was hidden, because the taxi never took a client from another one. The result supports a more careful claim than note 07: a policy that sends taxis from low-demand zones to better ones helps when taxis are many, and not otherwise. It does not show a general gain of 16 %.
