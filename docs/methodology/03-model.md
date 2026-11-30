# 03 — Model

This note describes the learning problem, the learned policy (a shared Double DQN, `taxi/model.py` and `taxi/train.py`), the three rules it is compared with (`taxi/policies.py`), the evaluation protocol (`taxi/evaluate.py`), the results of run 1 and the plan of run 3. Training reads the train split and chooses the model on the validation split; the test split is evaluated once ([01](01-data.md#split)). All of it runs inside the simulator of [02](02-simulator.md). Outputs go to `outputs/` (or `TAXI_OUT`): `dqn_best.npz`, `dqn_last.npz`, `dqn_last.pt`, `train_log.csv`, `eval_<split>_summary.csv`, `eval_<split>_by_hour.csv`, `eval_<split>_by_day.csv`, `eval_<split>_paired.csv`, and the figures of `taxi.report`.

## The problem

| Item | Choice | Source |
|---|---|---|
| Objective | Cut the **empty share** of the whole fleet: on-duty time without a client / on-duty time, yellow and green pooled by taxi-minutes | User, 2026-11-19 |
| Co-metric | **Served share**: clients matched / clients arrived. Reported, not optimised directly | User, 2026-11-19 |
| Not optimised | Driver income. Fares are not read ([01](01-data.md)) | User, 2026-11-19 |
| Lever | Where an idle taxi waits: stay, or drive empty to a nearby zone | User, 2026-11-19 |
| Who decides | Every idle taxi of both fleets, with one shared network | Implementation choice |

**On-duty time is fixed** by the fleet profile ([02](02-simulator.md#fleet-size-and-profile)): no policy changes how many taxis are on duty. So the empty share can only fall if the fleet serves more trips (busy time goes up). A repositioning minute and a waiting minute count the same in the metric.

## State: what an idle taxi sees

`features(sim, idx)` in `taxi/policies.py`. For the taxi's own zone and its 8 nearest zones (9 candidates), `N_PER` = 10 values each:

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
| 9 | Clients of its colour lost in the zone in the last ~30 minutes (`sim.lost`, exponential decay, 30 min) | log(1 + x) | Simulator; new in run 3 |
| 10 | B2 pressure: (expected clients in 30 min + waiting) / (idle + inbound + 1 if it is a move) | log(1 + x) | Simulator and forecast; new in run 3 |

Plus 10 global values: time of day (sin, cos), weekday (7 one-hot), colour (0 yellow, 1 green). Total `N_FEAT` = 9 × 10 + 10 = 100 (82 in run 1, which had features 1-8 only). The network adds a learned 16-dimension embedding of the taxi's zone. The run-1 model still runs: `NumpyPolicy` sees from the weight shape that it has fewer inputs and keeps the first 8 features of each candidate (`N_PER_V1`).

The forecast (features 1, 2 and the forecast part of 10) comes from the train years in every split, so the policy never sees the demand of the period it is evaluated on. On training days, the forecast includes the training day itself, as one day among the train years.

## Actions

9 actions: 0 = stay, k = 1..8 = drive empty to the k-th nearest zone (`City.NBR`). An action is masked (never chosen) when:

- the move is longer than `MAX_MOVE` = 20 minutes at the current hour, or
- the taxi is green and the zone is not in `ALLOWED` ([02](02-simulator.md#green-taxis)).

Staying is always allowed. A taxi that stays decides again 10 minutes later; a taxi that moves decides when it arrives; a taxi that is matched decides when its trip ends.

## Reward and discount

Each decision opens a transition that closes at the same taxi's next decision (semi-Markov):

- **reward** r = − (empty minutes of that taxi since the decision + move penalty × its repositioning minutes) / 60, in hours. Empty minutes include waiting and driving to a client, not the trip itself.
- **time elapsed** dt = minutes since the decision / 60, in hours (includes the trip if the taxi was matched).
- **target** y = r + γ^dt × Q_target(s′, argmax_a Q_online(s′, a)), with γ = 0.8 per hour (`--gamma`).

So the value of a state is minus the expected discounted empty hours still to come for that taxi. With γ = 0.8 per hour, an hour ahead weighs 0.8 and five hours ahead about 0.33.

**Move penalty = 0** (`--move-penalty 0`) in run 1 and run 3. The run-2 notebook used 0.5; it goes back to 0 because the metric does not count a repositioning minute differently from a waiting minute (lead, 2026-11-29).

**Going off duty is a cut, not an end** (`Agent.on_off`). When the simulator takes a taxi off duty, its open transition is closed with the features of the state it left in, and `done` = 0: the target bootstraps on that state as if the taxi had continued. Reason: off duty is drawn at random among idle taxis by the simulator, not chosen by the taxi. Ending the episode there would give the value 0 to that state while every reward is negative, so being idle when the fleet shrinks would look good. Cost: the bootstrapped value is an estimate for a future that does not happen in the simulation.

At the end of a simulated day (minute 1440) the open transitions of the taxis still on duty are not stored.

## Network

`build_net()` in `taxi/model.py`.

| Part | Setting |
|---|---|
| Input | 100 features + 16-dimension zone embedding (263 zones) = 116 |
| Body | Linear 116→256, ReLU, Linear 256→256, ReLU |
| Head | Dueling: value V (1) and advantages A (9); Q = V + A − mean(A) |
| Mask | Masked actions get Q = −1e9 |
| Shared | One network for every taxi of both colours; colour is a feature |

The trained weights are exported to `.npz` and run in numpy alone (`NumpyPolicy`), which is what the evaluation and the map use. Several files joined by `+` (`NumpyPolicy("a.npz+b.npz")`) make an **ensemble**: the Q-values of the networks are averaged, then the best allowed action is taken. `python -m taxi.model` checks that the numpy and torch forward passes agree (tolerance 1e-4) and that an ensemble of one network twice equals the network.

## Training

`python -m taxi.train`. Run 1 used `--days 500 --val-days 8 --eval-every 20` on a Kaggle GPU.

| Setting | Value | Status |
|---|---|---|
| Algorithm | Double DQN: online network picks the next action, target network gives its value | Choice |
| Target network | Soft update, τ = 0.005 per gradient step | Not tuned |
| Loss | Huber (`smooth_l1_loss`), gradient norm clipped at 10 | Not tuned |
| Optimiser | Adam, learning rate 3e-4 | Not tuned |
| Batch | 4,096 transitions | Not tuned |
| Updates | 1 gradient step per simulated minute, once the replay holds 20 × batch = 81,920 transitions | Not tuned |
| Replay | Ring buffer of 2,000,000 transitions on the training device (GPU on Kaggle); features in float16 | Choice |
| Exploration | ε-greedy; ε goes linearly from 0.5 to 0.02 over the first 70 % of the training days, then stays at 0.02. A random action is uniform over the allowed actions | Not tuned |
| Training days | Drawn at random, with replacement, from the 730 train days; simulator seed = `seed × 100000 + day number` | Choice |
| Discount | γ = 0.8 per hour | Not tuned |
| Seeds | Run 1: seed 0. Run 3: seeds 0 and 1, one Kaggle GPU notebook each, run in parallel | Choice |

Every taxi's transitions go into the same replay: one simulated day produces the experience of about 5,000 taxis.

## Model choice on validation days

Every `--eval-every` training days, and after the last one, the current weights are exported and run greedily on 8 fixed days of 2024 (`spread(366, 8, seed=7)`, simulator seeds 1000 to 1007). The weights with the **lowest fleet empty share** over these days are kept as `dqn_best.npz`. The served share is logged in `train_log.csv` but is not used for the choice.

From run 3 on, the choice **between methods** (DQN seed 0, seed 1, the ensemble, B3 flow, ES) is also made on 2024 days only. The test years are run once, in the final notebook, on the chosen model and the baselines.

## Baselines

All three use the same features, mask and action set as the DQN (`taxi/policies.py`).

| Name | Rule | Settings |
|---|---|---|
| B0 stay | Never move: wait where the last client left the taxi | none |
| B1 hotspot | Go to the allowed candidate (own zone included) with the most expected pickups this hour. Ignores other taxis. Ties go to staying | none |
| B2 balance | For each allowed candidate: (expected clients in the next 30 minutes + clients waiting) / (idle taxis + taxis freeing up within 15 min + 1 if it is a move), minus 0.02 per minute of drive. A move must beat staying by 0.15. A Gumbel noise of scale 0.05 is added, so taxis of one zone that decide in the same minute do not all go to the same place | `horizon` 30, `min_gain` 0.15, `drive_penalty` 0.02, `temp` 0.05. First choices, not tuned |

B0 is a lower bound (real drivers move); B2 is the reference a learned policy must beat. Their calibration against reality is in [02](02-simulator.md#calibration-check).

## Evaluation protocol

`python -m taxi.evaluate --split test --days 28` (and `--split val --days 16`), with any number of learned models (`--models NAME=file.npz`, an ensemble as `a.npz+b.npz`).

- Days: `spread(n_days, 28, seed=11)`, one day per block of the split.
- The k-th day uses simulator seed 5000 + k for **every policy**. The clients (arrivals, destinations, trip-time noise) come from a separate random generator, so every policy meets exactly the same clients; differences come from the decisions.
- Each day is a full day (00:00 to 24:00) after the 60-minute warm-up.
- Measures, for yellow, green and both: empty share, drive share (empty driving / on-duty time), served share, mean wait in minutes, moves per taxi-hour; and empty share and served share by hour (pooled over colours).
- Paired comparison (`eval_<split>_paired.csv`): per day, each policy's empty share minus the reference's (B2 by default); 95 % interval by bootstrap over the days; sign test on the days. The noise of one simulated day (same day, two seeds) was measured once, in run 1, with the former `taxi.noise`.

## Results of run 1

Kaggle run of 2026-11-19, 500 training days, model `dqn_best.npz` (kept in the repo as `models/dqn_v1.npz`). Both colours pooled.

| Policy | Test, 28 days: empty | served | moves per taxi-hour | Validation, 16 days: empty | served |
|---|---|---|---|---|---|
| B0 stay | 0.637 | 0.768 | 0 | 0.675 | 0.739 |
| B1 hotspot | 0.589 | 0.889 | 0.59 | 0.617 | 0.887 |
| B2 balance | 0.573 | 0.915 | 0.62 | 0.602 | 0.912 |
| DQN | 0.557 | 0.940 | 1.52 | 0.588 | 0.933 |

Paired comparison on the 28 test days (`taxi.noise`, since merged into `taxi.evaluate`; empty share, negative = less empty time):

| Policy − reference | Mean | 95 % interval | Days better |
|---|---|---|---|
| DQN − B2 | −1.55 pt | [−1.85, −1.28] | 28 / 28 |
| DQN − B1 | −3.25 pt | [−3.52, −2.99] | 28 / 28 |
| B2 − B1 | −1.70 pt | [−2.03, −1.35] | 27 / 28 |

The day-to-day spread of the DQN − B2 difference (sd 0.79 pt) is much larger than the noise of one simulated day (0.12 pt).

Reading:

- The DQN gains by **serving more clients** (0.940 against 0.915), not by waiting less: it drives empty more than twice as often as B2 (drive share 0.285 against 0.173).
- Even with 55 % of on-duty time idle, about 5 % of clients are lost at most hours (`eval_test_by_hour.csv`). The idle taxis are not where the lost clients are, which is what the run-3 features and the fleet-level methods target.

## Run 3 plan (decided 2026-11-29)

| Change | Why |
|---|---|
| Features 9 (lost clients) and 10 (B2 pressure) per candidate, `N_PER` 8 → 10 | About 5 % of clients are lost at every hour while 55 % of on-duty time is idle: show the network where clients are lost, and give it the per-candidate score of rule B2 |
| Move penalty back to 0 | The metric counts a repositioning minute like a waiting minute |
| Two DQNs, seeds 0 and 1, on two Kaggle GPU notebooks in parallel (`01_dqn_seed0`, `02_dqn_seed1`); Q-values averaged (`NumpyPolicy("a.npz+b.npz")`) | Less dependence on one training run; the two run at the same time |
| **B3 flow** (`taxi/flow.py`): a centralised min-cost rebalancing planner, no learning. For each colour it moves deciding idle taxis one at a time, always the move with the largest gain in expected served clients (Poisson value of the n-th taxi in a zone) minus a drive cost | A fleet-level rule: it sees all zones at once, which no single taxi does |
| **ES** (`taxi/es.py`, notebook `03_es`, CPU): direct policy search with Evolution Strategies on a small scoring policy that starts from rule B2; the score is the fleet empty share of full simulated days | Optimises the fleet objective itself, with no per-taxi reward; answers the limit "individual reward, fleet objective" below |
| Choice among all methods on 2024 days only; test 2025-2026 evaluated once, in the final notebook (`04_final`, CPU) | Keep the test years out of every choice |

Results: B3 ES is chosen on validation and lowers the test empty share by 4.63 points against B2 (28/28 days), 0.99 point below hand-tuned B3; the run-3 DQN (−1.50) does not beat the run-1 model (−1.61); seed 1 was never trained (no Kaggle GPU). Full table: [00](00-journal.md#run-3).

## Limits

1. **Individual reward, fleet objective.** Each taxi is rewarded for its own empty time. A taxi can take a client that another taxi would have served, which lowers its own empty time without lowering the fleet's. ES (run 3) scores the fleet directly.
2. **Taxis that decide in the same minute.** Since `DECISION_CHUNKS` = 4 they decide in 4 groups that see each other's moves ([02](02-simulator.md#one-simulated-day)); inside a group they still see the same counts. Run 1 had no groups.
3. **Demand = observed pickups only.** Clients who did not find a taxi, or took another mode, are not in the data.
4. **SHAPE_MIX profile.** The hourly fleet profile is half demand-driven and half flat by assumption ([02](02-simulator.md#fleet-size-and-profile)). The empty share at night depends on it.
5. **Mean durations with lognormal noise.** Trip times are the mean of the zone pair and hour with a spread of 0.3; empty drives use loaded-trip times. Traffic on a given day is not modelled.
6. **Settings not tuned.** γ, ε schedule, learning rate, network size, B2 settings and the simulator constants are first choices.
7. **Model choice on empty share only.** A checkpoint that cuts empty time while serving fewer clients would still be kept; served share is only reported.
8. **Training forecast is in-sample.** On training days, the expected-pickup features include the training day itself (as one of 730 days). On validation and test days they do not.

## Related notes

- [01 — Data](01-data.md): tables and split.
- [02 — Simulator](02-simulator.md): the environment, constants and calibration.
- [00 — Journal](00-journal.md): decisions and dates.
