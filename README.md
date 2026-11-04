# TAXI_ML — Smart Taxi Dispatch and Repositioning

A Machine Learning project that aims to predict **where an idle taxi should go** to maximize passenger pickups while limiting empty travel and waiting time.

## Problem

Reposition an idle taxi between city zones to increase expected passenger pickups, while limiting empty travel.

## Data

Open dataset: **NYC Taxi Trip Records** (New York yellow and green taxi trips).

Raw files are not versioned (see `.gitignore`): download them and place them locally before running the pipeline.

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
└── .gitignore
```

The structure will be extended as the project progresses.
