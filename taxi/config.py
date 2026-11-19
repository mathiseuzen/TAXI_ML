"""Paths and fixed settings. On Kaggle, set TAXI_DATA to the attached dataset folder and TAXI_OUT to /kaggle/working."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("TAXI_RAW", ROOT / "data" / "raw"))
DATA = Path(os.environ.get("TAXI_DATA", ROOT / "data" / "processed"))  # compact tables built by taxi.prepare
OUT = Path(os.environ.get("TAXI_OUT", ROOT / "outputs"))  # models, results, figures

TYPES = ("yellow", "green")
N_ZONES = 263  # TLC zones 1-263; 264 and 265 are "unknown" and dropped
YEARS = {"train": (2022, 2023), "val": (2024,), "test": (2025, 2026)}  # chronological split
