"""Download NYC TLC yellow and green taxi trips (2022-01 to 2026-09), the zone lookup and the TLC monthly industry report.

Usage: python -m taxi.download
Files already present in data/raw/ are skipped, so the script can be re-run safely, except the monthly report
(tlc_monthly_report.csv: vehicles on the road per month, used for the fleet size), which the TLC updates every month and is fetched again.
"""
import sys
import urllib.error
import urllib.request
from .config import RAW as RAW_DIR

BASE = "https://d37ci6vzurychx.cloudfront.net"
TAXI_TYPES = ["yellow", "green"]
START, END = (2022, 1), (2026, 9)
MONTHLY_REPORT = "https://www.nyc.gov/assets/tlc/downloads/csv/data_reports_monthly.csv"


def months():
    year, month = START
    while (year, month) <= END:
        yield year, month
        month += 1
        if month > 12:
            year, month = year + 1, 1


def fetch(url, dest, refresh=False):
    """Return 'ok', 'skip' (already there) or an error message. Writes via a .part file."""
    if dest.exists() and not refresh:
        return "skip"
    tmp = dest.parent / (dest.name + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
        return "ok"
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return f"HTTP {e.code}"
    except OSError as e:
        tmp.unlink(missing_ok=True)
        return str(e)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(f"{BASE}/misc/taxi_zone_lookup.csv", RAW_DIR / "taxi_zone_lookup.csv")]
    jobs.append((MONTHLY_REPORT, RAW_DIR / "tlc_monthly_report.csv"))
    jobs.append((f"{BASE}/misc/taxi_zones.zip", RAW_DIR / "taxi_zones.zip"))  # zone shapes, for distances and the map
    for taxi_type in TAXI_TYPES:
        for year, month in months():
            name = f"{taxi_type}_tripdata_{year}-{month:02d}.parquet"
            jobs.append((f"{BASE}/trip-data/{name}", RAW_DIR / name))

    failed = []
    for url, dest in jobs:
        status = fetch(url, dest, refresh=dest.name == "tlc_monthly_report.csv")
        print(f"{status:>6}  {dest.name}")
        if status not in ("ok", "skip"):
            failed.append(dest.name)

    if failed:
        print(f"\n{len(failed)} file(s) failed: {', '.join(failed)}")
        return 1
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
