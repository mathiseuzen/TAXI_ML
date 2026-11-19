"""Build the zip to upload as a Kaggle dataset: the compact tables (from taxi.prepare) and the taxi package.

Usage: python kaggle/build_dataset.py      -> dist/taxi_fleet_kaggle.zip (about 35 MB)
On Kaggle: Datasets > New dataset > upload the zip (Kaggle extracts it), then attach it to kaggle/taxi_fleet_train.ipynb.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ["demand.parquet", "od.parquet", "zones.npz", "fleet.csv"]


def main():
    data = ROOT / "data" / "processed"
    missing = [t for t in TABLES if not (data / t).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {data}: run python -m taxi.prepare first")
    out = ROOT / "dist" / "taxi_fleet_kaggle.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for t in TABLES:
            z.write(data / t, f"processed/{t}")
        for p in sorted((ROOT / "taxi").glob("*.py")):
            z.write(p, f"taxi/{p.name}")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
