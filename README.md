# TAXI_ML — Moving idle taxis to cut empty time

Machine learning project on the NYC TLC trip records (yellow and green taxis, January 2022 to September 2026).

**Goal:** cut the **empty share** of the whole fleet (on-duty time without a client, waiting or driving empty) by telling idle taxis where to wait. The share of clients served is reported next to it. Driver income is not optimised.

**Methods**, all run in a simulator of the real fleets (about 2,200 to 3,100 yellow and 45 to 75 green taxis on the road, from the TLC monthly report):

- rules: B0 stay, B1 go to the busiest nearby zone, B2 balance clients and taxis;
- DQN (reinforcement learning): one Double DQN shared by every taxi;
- B3 flow: a central min-cost rebalancing planner, no learning;
- ES: Evolution Strategies searching a small scoring policy directly on the fleet empty share;
- **B3 ES**: Evolution Strategies learning the five settings of the B3 planner (the final policy).

## Results (test 2025-2026, 28 days, same clients for every policy)

| Policy | Empty share | Clients served | vs B2 (points, 95 % CI) | Days better than B2 |
|---|---|---|---|---|
| B0 stay | 0.637 | 0.768 | +6.46 | 0/28 |
| B2 balance (best rule, baseline) | 0.573 | 0.914 | 0 | |
| DQN (run 1 / run 3) | 0.556 / 0.558 | 0.940 | −1.61 / −1.50 | 28/28 |
| ES (linear rule) | 0.561 | 0.935 | −1.12 | 28/28 |
| B3 flow | 0.536 | 0.962 | −3.64 | 28/28 |
| **B3 ES** (chosen on 2024) | **0.526** | **0.970** | **−4.63** [−5.01, −4.24] | **28/28** |

The advantage of B3 ES keeps its sign in all 10 changed simulator settings. Full report: `report/main.pdf`. Method and decisions: `docs/methodology/`.

## Pipeline

| Step | Command | Where | Output |
|---|---|---|---|
| 1. Download the raw data (3.2 GB) | `python -m taxi.download` | local | `data/raw/` |
| 2. Build the compact tables (about 5 min) | `python -m taxi.prepare` | local | `data/processed/` (34 MB) |
| 3. Build the Kaggle data zip and the notebooks | `python kaggle/build.py` | local | `dist/taxi_fleet_data.zip`, `kaggle/0*.ipynb` |
| 4. Train, choose, evaluate | the five notebooks below | Kaggle | notebook outputs |
| 5. Watch the fleet on the map (demo) | `python -m taxi.viz [--split test] [--model file.npz]` | local | window: B3 ES, the rules, B3 flow and the DQN |
| 6. Draw the report figures | `TAXI_OUT=outputs/run3 python -m taxi.report --out report/figures` | local | `report/figures/` |

## On Kaggle

The dataset only holds the data tables (`processed/`: demand, od, zones, fleet); a dataset uploaded for an earlier run works as is. Each notebook carries the `taxi/` code inside it, so rerun `python kaggle/build.py` after any code change.

1. *Datasets > New dataset*: upload `dist/taxi_fleet_data.zip`.
2. *Code > New notebook > File > Import notebook*, once per notebook, each with the dataset as input:

| Notebook | Accelerator | What it does |
|---|---|---|
| `01_dqn_seed0` | GPU | trains a DQN, seed 0 |
| `02_dqn_seed1` | GPU | trains a DQN, seed 1 (in parallel with 01) |
| `03_es` | CPU | Evolution Strategies on the linear rule (in parallel) |
| `05_es_flow` | CPU | Evolution Strategies on the settings of B3 (in parallel) |
| `04_final` | CPU | after 01-03 and 05, with their outputs added as inputs: model choice on 2024, test years once, sensitivity |

## Data split

| Split | Years | Used for |
|---|---|---|
| train | 2022-2023 | training days; the demand forecast the taxis see |
| val | 2024 | every choice: checkpoint, seed, method |
| test | 2025-2026 | the final comparison, once |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # torch is only needed to train
```

## Repository

```
taxi/              the package: download, prepare, sim, policies, model, train, flow, es, evaluate, sensitivity, report, viz
kaggle/            build.py and the five notebooks it writes
docs/methodology/  00-journal (decisions and log), 01-data, 02-simulator, 03-model
docs/reference/    TLC user guide and data dictionaries (PDF)
models/            dqn_v1.npz (run-1 DQN, packed into the final notebook), b3_es.npz (the final policy B3 ES)
outputs/run3/      CSV results of the final Kaggle run (validation, test, sensitivity, learning logs)
report/            the LaTeX report (main.tex, main.pdf) and its figures
presentation/      the slides (.pptx and .pdf) and demo.gif (B2 vs B3 ES on the map, same day and clients)
data/, outputs/, dist/   not versioned
```

The earlier version (single-taxi Q-learning, income objective) is in git history only, last in commit `c2be716` (`archive/`).

**Yellow vs green:** yellow taxis may pick up anywhere. Green taxis may not pick up street hails in Manhattan below W 110 St / E 96 St nor at the airports; in the simulator a green taxi serves only green clients and moves only to zones where green pickups exist.
