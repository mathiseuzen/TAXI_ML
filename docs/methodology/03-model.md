# 03 — Model

This note describes the learning problem, the learned policy (a shared Double DQN, `taxi/model.py` and `taxi/train.py`), the three rules it is compared with (`taxi/policies.py`) and the evaluation protocol (`taxi/evaluate.py`). Training reads the train split and chooses the model on the validation split; evaluation runs once on the test split ([01](01-data.md#split)). All of it runs inside the simulator of [02](02-simulator.md). Outputs go to `outputs/` (or `TAXI_OUT`): `dqn_best.npz`, `dqn_last.npz`, `dqn_last.pt`, `train_log.csv`, `eval_<split>_summary.csv`, `eval_<split>_by_hour.csv`, and the figures of `taxi.report`.

## The problem

| Item | Choice | Source |
|---|---|---|
| Objective | Cut the **empty share** of the whole fleet: on-duty time without a client / on-duty time, yellow and green pooled by taxi-minutes | User, 2026-11-19 |
| Co-metric | **Served share**: clients matched / clients arrived. Reported, not optimised directly | User, 2026-11-19 |
| Not optimised | Driver income. Fares are not read ([01](01-data.md)) | User, 2026-11-19 |
| Lever | Where an idle taxi waits: stay, or drive empty to a nearby zone | User, 2026-11-19 |
| Who decides | Every idle taxi of both fleets, with one shared network | Implementation choice |

A served client turns empty time into busy time, so the two metrics often move together. They can also diverge: an empty drive adds empty time now for a possible client later.

## State: what an idle taxi sees

`features(sim, idx)` in `taxi/policies.py`. For the taxi's own zone and its 8 nearest zones (9 candidates), 8 values each:

| # | Feature | Transform | Source |
|---|---|---|---|
| 1 | Expected pickups this hour (its colour, weekday, hour, zone) | log(1 + x) | Train-year mean (`City.H`) |
| 2 | Expected pickups next hour | log(1 + x) | Train-year mean |
| 3 | Idle taxis of its colour in the zone now (the taxi itself included in its own zone) | log(1 + x) | Simulator |
| 4 | Clients of its colour waiting in the zone | log(1 + x) | Simulator |
| 5 | Pickups of its colour in the last ~30 minutes (exponential decay, 30 min) | log(1 + x) | Simulator |
| 6 | Taxis of its colour that will free up in the zone within 15 minutes (end of trip, move or pickup drive there) | log(1 + x) | Simulator |
| 7 | Drive time to the zone (0 for staying) | minutes / 30 | `TT`, train years |
| 8 | Move allowed | 0 / 1 | Mask, below |

Plus 10 global values: time of day (sin, cos), weekday (7 one-hot), colour (0 yellow, 1 green). Total `N_FEAT` = 9 × 8 + 10 = 82. The network adds a learned 16-dimension embedding of the taxi's zone.

The forecast (features 1 and 2) comes from the train years in every split, so the policy never sees the demand of the period it is evaluated on. On training days, the forecast includes the training day itself, as one day among the train years.

## Actions

9 actions: 0 = stay, k = 1..8 = drive empty to the k-th nearest zone (`City.NBR`). An action is masked (never chosen) when:

- the move is longer than `MAX_MOVE` = 20 minutes at the current hour, or
- the taxi is green and the zone is not in `ALLOWED` ([02](02-simulator.md#green-taxis)).

Staying is always allowed. A taxi that stays decides again 10 minutes later; a taxi that moves decides when it arrives; a taxi that is matched decides when its trip ends.

## Reward and discount

Each decision opens a transition that closes at the same taxi's next decision (semi-Markov):

- **reward** r = − (empty minutes of that taxi since the decision) / 60, in hours. It includes waiting and driving to a client, not the trip itself.
- **time elapsed** dt = minutes since the decision / 60, in hours (includes the trip if the taxi was matched).
- **target** y = r + γ^dt × Q_target(s′, argmax_a Q_online(s′, a)), with γ = 0.8 per hour (`--gamma`).

So the value of a state is minus the expected discounted empty hours still to come for that taxi. With γ = 0.8 per hour, an hour ahead weighs 0.8 and five hours ahead about 0.33.

**Going off duty is a cut, not an end** (changed on 2026-11-19, `Agent.on_off`). When the simulator takes a taxi off duty, its open transition is closed with the features of the state it left in, and `done` = 0: the target bootstraps on that state as if the taxi had continued. Reason (coordinator, 2026-11-19): off duty is drawn at random among idle taxis by the simulator, not chosen by the taxi. Ending the episode there would give the value 0 to that state while every reward is negative, so being idle when the fleet shrinks would look good, and taxis would learn to stay idle. Cost: the bootstrapped value is an estimate for a future that does not happen in the simulation. As a result, `done` is now always 0 in the replay.

At the end of a simulated day (minute 1440) the open transitions of the taxis still on duty are not stored: `agent.begin` starts the next day with no pending transition.

## Network

`build_net()` in `taxi/model.py`.

| Part | Setting |
|---|---|
| Input | 82 features + 16-dimension zone embedding (263 zones) = 98 |
| Body | Linear 98→256, ReLU, Linear 256→256, ReLU |
| Head | Dueling: value V (1) and advantages A (9); Q = V + A − mean(A) |
| Mask | Masked actions get Q = −1e9 |
| Shared | One network for every taxi of both colours; colour is a feature |

The trained weights are exported to `.npz` and run in numpy alone (`NumpyPolicy`), which is what the evaluation and the map use. `python -m taxi.model` checks that the numpy and torch forward passes agree (tolerance 1e-4).

## Training

`python -m taxi.train`. Defaults in the code; the Kaggle notebook runs `--days 500 --val-days 8 --eval-every 20`.

| Setting | Value | Status |
|---|---|---|
| Algorithm | Double DQN: online network picks the next action, target network gives its value | Choice |
| Target network | Soft update, τ = 0.005 per gradient step | Not tuned |
| Loss | Huber (`smooth_l1_loss`), gradient norm clipped at 10 | Not tuned |
| Optimiser | Adam, learning rate 3e-4 | Not tuned |
| Batch | 4,096 transitions | Not tuned |
| Updates | 1 gradient step per simulated minute, once the replay holds 20 × batch = 81,920 transitions | Not tuned |
| Replay | Ring buffer of 2,000,000 transitions, kept on the training device (GPU on Kaggle); features stored in float16 | Choice; reason: to be confirmed |
| Exploration | ε-greedy; ε goes linearly from 0.5 to 0.02 over the first 70 % of the training days, then stays at 0.02. A random action is uniform over the allowed actions | Not tuned |
| Training days | Drawn at random, with replacement, from the 730 train days; simulator seed = `seed × 100000 + day number` | Choice |
| Discount | γ = 0.8 per hour | Not tuned |
| Days | 400 by default, 500 in the notebook (about 2 hours on a Kaggle GPU according to the notebook; the session limit is 12 hours) | Not tuned |

Every taxi's transitions go into the same replay: one simulated day produces the experience of about 5,000 taxis.

## Model choice on validation days

Every 20 training days, and after the last one, the current weights are exported and run greedily (no random action) on 8 fixed days of 2024. The days are chosen by `spread(366, 8, seed=7)`: the year is cut into 8 blocks and one day is drawn in each. Simulator seeds are 1000 to 1007. The weights with the **lowest fleet empty share** over these days are kept as `dqn_best.npz`. The served share is logged in `train_log.csv` but is not used for the choice.

## Baselines

All three use the same features, mask and action set as the DQN (`taxi/policies.py`).

| Name | Rule | Settings |
|---|---|---|
| B0 stay | Never move: wait where the last client left the taxi | none |
| B1 hotspot | Go to the allowed candidate (own zone included) with the most expected pickups this hour. Ignores other taxis. Ties go to staying | none |
| B2 balance | For each allowed candidate: (expected clients in the next 30 minutes + clients waiting) / (idle taxis + taxis freeing up within 15 min + 1 if it is a move), minus 0.02 per minute of drive. A move must beat staying by 0.15. A Gumbel noise of scale 0.05 is added, so taxis of one zone that decide in the same minute do not all go to the same place | `horizon` 30, `min_gain` 0.15, `drive_penalty` 0.02, `temp` 0.05. How they were chosen: to be confirmed |

B0 is a lower bound (real drivers move); B2 is the reference a learned policy must beat. Their calibration against reality is in [02](02-simulator.md#calibration-check).

## Evaluation protocol

`python -m taxi.evaluate --split test --days 28` (the notebook also runs `--split val --days 16`).

- Days: `spread(n_days, 28, seed=11)`, one day per block of the split.
- The k-th day uses simulator seed 5000 + k for **every policy**. Same days, same seeds, same fleet profile.
- Each day is a full day (00:00 to 24:00) after the 60-minute warm-up.
- Measures, for yellow, green and both: empty share, drive share (empty driving / on-duty time), served share, mean wait in minutes, moves per taxi-hour; and empty share and served share by hour (pooled over colours).
- The DQN is run greedily from `dqn_best.npz`. If the file is missing, only the baselines run.
- Test days are used once, for this table. Nothing is chosen on them.

Same seed does not mean exactly the same clients. The simulator uses one random generator for arrivals, destinations, matching order, trip noise, off duty, and the B2 noise. As soon as two policies make different decisions, the generator is used differently and the later clients are other draws from the same distribution. The comparison is fair in distribution, but not paired client by client.

## Results

To be filled after the Kaggle run (`eval_test_summary.csv`, `eval_val_summary.csv`, `train_log.csv`, figures `summary_test.png`, `empty_by_hour_test.png`, `training.png`).

Baselines already measured (yellow, from [02](02-simulator.md#calibration-check)):

| Policy | 4 test days: empty share | served share |
|---|---|---|
| B0 stay | 0.641 | 0.776 |
| B1 hotspot | 0.597 | 0.883 |
| B2 balance | 0.577 | 0.917 |
| DQN | to be filled | to be filled |

## Limits

1. **Individual reward, fleet objective.** Each taxi is rewarded for its own empty time. A taxi can take a client that another taxi would have served, which lowers its own empty time without lowering the fleet's. The shared network and the features on other taxis reduce this, but the reward does not measure the fleet.
2. **Taxis that decide in the same minute see the same counts.** The idle and inbound counts are computed once per minute; several taxis of a zone can choose the same move without knowing it. B2 adds noise for this; the DQN is greedy at evaluation and has no such noise.
3. **Demand = observed pickups only.** Clients who did not find a taxi, or took another mode, are not in the data. A policy cannot create demand that the data does not show.
4. **SHAPE_MIX profile.** The hourly fleet profile is half demand-driven and half flat by assumption ([02](02-simulator.md#fleet-size-and-profile)). The empty share at night depends on it.
5. **Mean durations with lognormal noise.** Trip times are the mean of the zone pair and hour with a spread of 0.3; empty drives use loaded-trip times. Traffic on a given day is not modelled.
6. **Settings not tuned.** γ, ε schedule, learning rate, network size, B2 settings and the simulator constants are first choices. Only the model checkpoint is chosen on validation.
7. **Model choice on empty share only.** A checkpoint that cuts empty time while serving fewer clients would still be kept; served share is only reported.
8. **Training forecast is in-sample.** On training days, the expected-pickup features include the training day itself (as one of 730 days). On validation and test days they do not.

## Related notes

- [01 — Data](01-data.md): tables and split.
- [02 — Simulator](02-simulator.md): the environment, constants and calibration.
- [00 — Journal](00-journal.md): decisions and dates.
