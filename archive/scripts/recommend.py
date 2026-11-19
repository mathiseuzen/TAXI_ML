"""Where should an idle taxi go? Usage: python scripts/recommend.py --weekday 4 --hour 18 --zone 161

weekday: 0 = Monday to 6 = Sunday. zone: TLC zone ID (see data/raw/taxi_zone_lookup.csv).
Reads the policy saved by scripts/run_policy.py. Prints the recommended action and the value of each option.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import policy as pol

LOOKUP = Path(__file__).resolve().parent.parent / "data" / "raw" / "taxi_zone_lookup.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekday", type=int, required=True, choices=range(7))
    ap.add_argument("--hour", type=int, required=True, choices=range(24))
    ap.add_argument("--zone", type=int, required=True)
    a = ap.parse_args()

    Q, zones, neigh = pol.load()
    names = pd.read_csv(LOOKUP).set_index("LocationID")
    label = lambda zid: f"{zid} {names.loc[zid, 'Zone']} ({names.loc[zid, 'Borough']})"  # noqa: E731
    if a.zone not in zones:
        raise SystemExit(f"Zone {a.zone} is not one of the {len(zones)} simulated zones.")
    z = int(np.searchsorted(zones, a.zone))
    q = Q[a.weekday, a.hour, z]
    options = [z] + list(neigh[z])
    best = int(q.argmax())

    print(f"Taxi idle in {label(a.zone)}, weekday {a.weekday}, {a.hour}:00")
    print("Recommendation:", "stay" if best == 0 else f"go to {label(int(zones[options[best]]))}")
    print("\nOption                                         value (USD, discounted)")
    for i in np.argsort(-q):
        print(f"{'stay' if i == 0 else label(int(zones[options[i]])):45s}  {q[i]:8.1f}")
    if not (q != 0).any():
        print("\nThis state was never visited in training: the default is to stay.")


if __name__ == "__main__":
    main()
