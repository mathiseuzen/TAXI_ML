# TAXI_ML — Smart Taxi Dispatch and Repositioning

A Machine Learning project that aims to predict **where an idle taxi should go** to maximize passenger pickups while limiting empty travel and waiting time.

## Problem

Reposition an idle taxi between city zones to increase expected passenger pickups, while limiting empty travel.

## Data

Open dataset: **NYC Taxi Trip Records**, yellow and green taxis, monthly files in PARQUET format, January 2022 to September 2026.

Data is not versioned on GitHub (see `.gitignore`). To download it into `data/raw/`:

```bash
python scripts/download_data.py
```

Files already downloaded are skipped. Reference documents (data dictionaries) are in `docs/reference/`.

## Formulation

| Element | Description |
|---|---|
| **State** | Current zone, time of day, historical zone demand, estimated idle time |
| **Actions** | Stay in place, or move to a feasible neighboring zone |
| **Reward** | Simulated fare income − repositioning cost − waiting cost − operating cost |

## Work Plan

1. **Aggregation**: group trips by time slot and zone.
2. **Simulator**: build a zone-based simulator with explicit pickup and travel assumptions.
3. **Policy**: train a repositioning policy (reinforcement learning or an equivalent method).
4. **Evaluation**: test on dates later than the training period, to avoid temporal leakage.

## Baselines

- **Stay-put**: the taxi never moves.
- **Highest-demand zone**: the taxi moves toward the zone with the most historical demand.

## Analysis Questions

- How does the policy change during rush hour?
- How sensitive are the results to travel costs?
- Which aspects of demand cannot be observed from completed trips (unmet demand, riders who give up, etc.)?

## Repository Structure

```
TAXI_ML/
├── README.md
├── .gitignore
├── scripts/
│   └── download_data.py
├── docs/
│   └── reference/      # data dictionaries (PDF)
└── data/               # not versioned
    └── raw/
```
