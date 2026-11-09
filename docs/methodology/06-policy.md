# 06 — Learned policy

The policy decides, for an idle taxi, **where to go and when**: stay, or drive to one of the nearest zones. It is learned inside the simulator of [05-simulator](05-simulator.md) and compared with the two baselines of [04-baseline](04-baseline.md). The code is in `scripts/policy.py` (algorithm), `scripts/run_policy.py` (tuning, evaluation), `scripts/recommend.py` (query), `scripts/run_sensitivity.py` and `scripts/plot_policy.py`.

## The decision problem

| Element | Definition |
|---|---|
| State | Weekday (7), hour (24) and current zone (260): 43,680 states. |
| Actions | 0 = stay; 1 to 8 = go to the k-th nearest zone (k = 8, team decision). 9 actions. |
| Reward | Fare earned minus the empty-travel cost (12.5 USD per 100 km since 2026-11-09, 8 before; the results of this note used 8), summed over one decision. |
| Time | A decision lasts as long as the empty drive, the wait for a client and the trip. A taxi with no client at the end of the hour decides again at the next hour. |

"Where" is the target zone, "when" is the hours of the day at which the policy chooses to move instead of staying.

## Algorithm: tabular Q-learning

`Q[weekday, hour, zone, action]` is the expected discounted income of taking the action in the state and then acting greedily. After a decision with reward `r` and elapsed time `dt` hours, the target is `r + gamma_h^dt × max Q(next state)`. The discount `gamma_h` is per hour.

| Setting | Value |
|---|---|
| Taxis learning in parallel | 20,000, each starting from a random weekday, hour and zone |
| Decisions per taxi | 6,000 |
| Exploration | Random action with probability going from 0.30 to 0.05 over the run |
| Update | Each batch updates every visited (state, action) once, with the mean of its targets. Learning rate `max(0.02, visits^-0.6)`. |
| Unvisited states | Q = 0, so the greedy choice is to stay. Weighted by 2025-2026 pickups, 100 % of the states are visited in training. |

The policy is learned on the **train parameters** (2022-2024) only. It is then run unchanged on the test parameters (2025-2026), which have different demand, fares and flows.

## Choosing the discount

`gamma_h` is chosen among four values by the income on the train parameters. This choice is in-sample. The test parameters are never used to choose anything.

| `gamma_h` | Net USD per hour (train parameters) |
|---|---|
| **0.70** | **54.36** |
| 0.80 | 54.04 |
| 0.90 | 48.31 |
| 0.95 | 42.08 |

A lower discount gives more income. Earlier exploratory runs (1,500 and 4,000 decisions, not saved) showed the same direction, and a longer training also helped. The best value, 0.70, is at the lower end of the tried range and close to 0.80, so the choice is stable, but values below 0.70 were not tried. A discount of 0.70 per hour means the policy looks about three hours ahead.

## Results

Net USD per taxi-hour, mean over the day. Mean of 3 runs of 3,000 taxis for 24 hours (seeds 1 to 3). `alpha` = 1.218, calibrated as in note 05.

| Parameters | Policy | Net USD per hour | Trips per hour | Empty cost per hour |
|---|---|---|---|---|
| train (2022-2024, in-sample) | B1 highest-demand zone | 36.66 | 1.72 | 2.34 |
| train | B2 stay put | 35.91 | 1.99 | 0.00 |
| train | **Q-learning policy** | **54.36** | 2.88 | 0.14 |
| test (2025-2026) | B1 highest-demand zone | 39.80 | 1.66 | 2.18 |
| test | B2 stay put | 51.07 | 2.47 | 0.00 |
| test | **Q-learning policy** | **59.38** | 2.76 | 0.15 |

On the test parameters the policy is about 16 % above the better baseline (B2). On the train parameters it is about 48 % above, but that number is in-sample. The gap is smaller on test because B2 gains a lot from the higher demand of 2025-2026 (see note 05).

The policy sends **19.8 %** of idle taxis elsewhere (weighted by 2025-2026 pickups). Its empty cost is about 0.15 USD per hour, against 2.2 USD for B1: it makes short moves to a neighbouring zone, not long drives.

## Reading the charts

`reports/figures/policy_vs_baselines_by_hour.png`: net income and trips per hour, by hour of day.

- The policy is above both baselines at almost every hour, in both periods.
- **Exception: about 1 h to 4 h.** B1 is higher than the policy there (for example about 45 against 40 USD per hour at 2 to 3 h on the test parameters). The policy can only reach the 8 nearest zones, while B1 goes straight to the best zone in the city, usually an airport.
- The policy makes 2.8 to 3.5 trips per hour in the day. This is close to the ceiling set by the trip duration alone: with a 16.7 minute trip, a taxi that never waits makes about 3.6 trips per hour. See the first limit below.

`reports/figures/policy_where_when.png`:

- **When.** The policy mostly moves taxis in the early morning: up to about 80 % of idle taxis from 3 h to 5 h on weekdays, and from 4 h to 6 h at weekends. The rest of the day it moves 5 to 15 %. This matches note 05: moving is worth it when the current zone is quiet.
- **Where.** The most frequent destinations are Midtown Center, Times Sq/Theatre District and South Ozone Park, then Midtown North, Murray Hill, East Elmhurst, Gramercy, Long Island City/Hunters Point, Upper East Side North and UN/Turtle Bay South. Most are central Manhattan zones with high demand.

## Using the policy

```bash
python scripts/run_policy.py          # tune, train, evaluate; writes the policy to data/processed/policy_q.npz
python scripts/recommend.py --weekday 2 --hour 4 --zone 161
```

`recommend.py` prints the action and the value of each option. For example, a taxi idle in Midtown Center on Wednesday at 4:00 should stay (value 221.5), ahead of Midtown North (207.2). The values are discounted dollars, so they are comparable between options of one state, not a prediction of income.

`reports/policy_recommendations.csv` lists the action for all 43,680 states, with the Q-values, the weight of each zone in the slot, and whether the state was seen in training.

## Limits

- **One taxi at a time.** Each taxi in the simulator is alone: a taxi that goes to a busy zone finds a client almost at once, as if no other taxi went there. If a whole fleet followed the policy, the destination zones would saturate. The gains above are therefore **overestimated**. The high trips per hour (up to 3.5) show it. The rate cap described below is a first test of this.
- **Calibration, not measurement.** `alpha` is fitted so that a taxi that stays put makes 2 trips per hour. No absolute dollar figure here is a prediction of real income.
- **Only the 8 nearest zones.** The policy cannot reach a distant zone in one decision. It can go there in several hops, one decision per hour at most.
- **Fixed table, no generalisation.** Q is a table: a state is learned independently of its neighbours. It does not adapt to demand that changed after 2022-2024, except through the state it is in.
- **Short horizon.** With a discount of 0.70 per hour, the policy ignores what happens more than a few hours later.
- **In-sample tuning.** The discount was chosen on the train parameters, which are also the ones it was learned on.

## Sensitivity to the assumptions

`scripts/run_sensitivity.py` retrains the policy once per setting, changing one assumption at a time, and compares it with the baselines (recalibrating `alpha` where needed):

| Assumption | Values |
|---|---|
| Trips per hour of a taxi that stays put (sets `alpha`) | 1.5, **2**, 2.5 |
| Empty-travel cost per 100 km | 4, **8**, 16 USD |
| Neighbouring zones the policy can reach | 4, **8**, 12 |
| Cap on the pickups per hour one taxi can get in a zone (a crude stand-in for competition) | 12, 20, **none** |

**Status: only partly run.** The run was stopped by the system for lack of memory after two settings, so the cost, neighbour and cap results, and the sensitivity figure (`policy_sensitivity.png`), do not exist yet. The two settings that finished:

| Trips per hour when staying put | Policy | B1 | B2 |
|---|---|---|---|
| 1.5 (train parameters) | 46.6 | 35.9 | 26.1 |
| 1.5 (test parameters) | 50.8 | 39.1 | 38.7 |
| 2 (base, train parameters) | 54.4 | 36.7 | 35.9 |
| 2 (base, test parameters) | 59.4 | 39.8 | 51.1 |

The base case reproduces the main results exactly. With a lower target the policy is still ahead of both baselines on test, by about 30 % over the better one. The other three assumptions, and in particular the cap, remain to be tested before the size of the gain is trusted.
