# TAXI_ML — Moving idle taxis to cut empty time

Machine learning project on the NYC TLC trip records (yellow and green taxis, January 2022 to September 2026).

**Goal:** reduce the share of time a taxi spends without a client (waiting, or driving empty) for the **whole fleet**, by sending idle taxis where the clients will be, by hour and day. Income is not optimised. The share of clients served is reported next to it, so that a policy cannot look good by abandoning clients.

**Model:** one Q-network (Double DQN) shared by every taxi of both fleets, trained in a simulator of the real fleets (≈ 2,200 to 3,100 yellow and 45 to 75 green taxis on the road at a time, from the TLC monthly report). It is compared with three rules: B0 stay put, B1 go to the busiest nearby zone, B2 balance clients and taxis.

The earlier version of the project (single-taxi Q-learning, income objective, older simulator) is in `archive/`. Its results are not comparable with the new ones.

## Pipeline

| Step | Command | Where it runs | Output |
|---|---|---|---|
| 1. Download the raw data (3.2 GB) | `python -m taxi.download` | local | `data/raw/` |
| 2. Build the compact tables (≈ 5 min) | `python -m taxi.prepare` | local | `data/processed/` (34 MB) |
| 3. Build the Kaggle zip | `python kaggle/build_dataset.py` | local | `dist/taxi_fleet_kaggle.zip` |
| 4. Train, evaluate, draw | `kaggle/taxi_fleet_train.ipynb` | Kaggle, GPU | `taxi_outputs.zip` |
| 5. Watch the fleet on the map | `python -m taxi.viz` | local | window |

Steps 4 can also run locally: `python -m taxi.train`, `python -m taxi.evaluate --split test`, `python -m taxi.report`.

### On Kaggle

1. *Datasets > New dataset*: upload `dist/taxi_fleet_kaggle.zip` (Kaggle unzips it).
2. *Code > New notebook > File > Import notebook*: `kaggle/taxi_fleet_train.ipynb`. Accelerator: GPU. *Add Input*: the dataset of step 1.
3. *Run all* (≈ 2 h for 500 training days). Download `taxi_outputs.zip` from the *Output* tab and unzip it into `outputs/`.

## Data split

| Split | Years | Used for |
|---|---|---|
| train | 2022-2023 | the simulated days the model learns on; the demand forecast that the taxis see |
| val | 2024 | choosing the saved model |
| test | 2025-2026 | the final comparison, once |

## The map

`python -m taxi.viz [--split test] [--model outputs/dqn_best.npz]`: the zones coloured by client demand (heatmap), the taxis moving on it (client on board, idle, driving empty), and sliders for the day, the hour, the demand level and the speed; buttons for the policy and the fleet colour. The DQN is offered when its model file exists.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # torch is only needed to train
```

## Repository

```
taxi/            the package: config, download, prepare, sim, policies, model, train, evaluate, report, viz
kaggle/          build_dataset.py (zip for Kaggle) and taxi_fleet_train.ipynb
docs/methodology 00-journal (decisions and log), 01-data, 02-simulator, 03-model
docs/reference/  TLC user guide and data dictionaries (PDF)
archive/         the earlier version: code, figures, notes
data/, outputs/, dist/   not versioned
```

**Yellow vs green:** yellow taxis may pick up anywhere. Green taxis may only pick up street hails outside Manhattan below W 110 St / E 96 St and outside the airports; in the simulator a green taxi only serves green clients and only moves to zones where green pickups exist.
