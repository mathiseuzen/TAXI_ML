# Oral questions: how the agent repositions, and what evidence we have

Based on the implementation (`scripts/fleet.py`, `run_cv.py`) and the results of notes 11, 12 and 13. All figures are simulator outputs, not real taxi data.

## Q1. How will your RL agent decide where to reposition an empty taxi to increase passenger pickups while minimizing unnecessary travel and waiting time?

**Model.** One tabular Q-learning agent. All taxis of the fleet share a single Q table and learn while the fleet runs (note 11). The objective is the fleet's, not the driver's: reduce the share of time without a client. Empty time is waiting plus empty driving.

| Element | Our choice |
|---|---|
| **State** | (weekday, hour, current zone, crowd bin). The crowd is the number of *other* idle taxis in the zone divided by the clients per hour of the zone, in 4 bins (edges 0.15, 0.5, 1.5). About 7 × 24 × 262 × 4 ≈ 176,000 states. |
| **Action** | Stay, or drive empty to one of the 8 nearest zones: 9 actions. |
| **When it decides** | When an idle taxi finishes a trip, and at each new hour. |
| **Reward** | Hours with a client since the last decision. Maximising it is the same as cutting empty time. |
| **Algorithm** | Q-learning, discount 0.70 per hour, learning rate max(0.02, visits^-0.6), random moves falling from 30 % to 5 % over 40 training weeks. |
| **Environment** | Zone simulator built from the NYC TLC yellow-taxi trips: clients arrive as a Poisson process at the observed pickup rates, destinations and durations come from observed flows, and the number of taxis on duty follows the TLC monthly report. |

**How this answers the question.**
- **More pickups.** The value of a move is the client time it brings in the next hours. A taxi goes where demand is high *and* where few other taxis are idle, because the crowd bin is in the state.
- **Less unnecessary travel.** An empty drive adds no client time, so it lowers the reward. The agent only moves when the expected gain in client time is larger than the time lost driving. Distance is not penalised in the reward, only through the time it takes. The cost in USD is reported but not optimised.
- **Less waiting.** Waiting in a zone with many idle taxis and few clients also earns nothing, so the agent leaves such zones.
- **Fleet view.** Sharing one table and one objective is how we make taxis avoid herding into one zone. This is only partial: taxis deciding in the same 5-minute step see the same crowd.

## Q2. What evidence will convince you that the agent learned a useful policy, rather than just performing well in the training environment?

**1. Chronological split, test never touched.**
- Train on 2022-2024, test once on 2025-2026.
- Nothing was chosen on the test period in the final run.

**2. Cross-validation by year.**
- Three folds, each leaving one year of 2022-2024 out.
- The held-out year is run with its own fleet profile.
- Years are not shuffled, so each fold is one real year.

**3. Baselines.**
- B2: the taxi stays put.
- B1: the taxi goes to the zone with the most pickups at that weekday and hour.

**Results** (empty share of time, lower is better; mean of 3 runs):

| Fold | B2 stay put | B1 | **Learned** | Served pickups, B2 / learned |
|---|---|---|---|---|
| val 2022 | 0.759 | 0.951 | **0.701** | 0.56 / 0.69 |
| val 2023 | 0.767 | 0.953 | **0.716** | 0.59 / 0.70 |
| val 2024 | 0.746 | 0.955 | **0.713** | 0.63 / 0.71 |
| test 2025-2026 | 0.709 | 0.962 | **0.699** | 0.67 / 0.70 |

**What this supports.**
- The learned policy is first in all four periods, on years it did not train on.
- It beats B1 by a wide margin. B1 sends every taxi to the same zones.
- The gain over staying put is real on the validation years (5.8, 5.1 and 3.3 points).

**What it does not support (said plainly).**
- On the test the gain over staying put is 1.0 point (0.699 against 0.709). It is probably inside the noise between runs, which we did not measure.
- The clearer evidence on the test is the served share: 0.70 against 0.67.
- By hour, the policy is better at night and in the evening (0.72 against 0.81 at 0 h) and **worse than staying put between about 6 h and 16 h**. A useful policy should not lose in the daytime. This is the main weakness.

**Evidence we would still add.**
- Several training seeds and a confidence interval on the gap.
- Separate the effect of a new year from the effect of a larger fleet (the test fleet is 25 % larger than the training fleet).
- Real-data validation: compare simulated empty share with the TLC report, which gives about 0.50 for real taxis.

## Limitations to state

1. **Absolute levels depend on the simulator.** Simulated empty share is 0.70 to 0.77, against about 0.50 in the TLC report. A client who finds no idle taxi in the zone is lost. Use the results for rankings, not levels.
2. **Parameters were fixed before the cross-validation**, partly after looking at 2022-2024 and 2025-2026 results (5 % random rate, crowd bins, discount 0.70 chosen on train). The estimate is not fully clean.
3. **The fleet shape over the day is an assumption** (taxis on duty proportional to occupied taxis). It was not varied and probably explains part of the behaviour by hour.
4. **One training run per fold**, so training randomness is mixed with the year effect.
5. **Lookup table.** No generalisation to a zone, hour or crowd level it has not seen. Only the 8 nearest zones are reachable, so an airport cannot be reached in one move.
6. **Simplified world.** Mean fares and durations, no traffic or weather, distances taken from loaded trips, yellow taxis only, observed pickups taken as the whole demand.
7. **Empty cost** of 0.125 USD/km is an assumption. It does not enter the learning reward.
