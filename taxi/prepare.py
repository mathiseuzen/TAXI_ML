"""Raw TLC files -> compact tables used by the simulator, the training and the map.

Usage: python -m taxi.prepare      (reads TAXI_RAW, writes TAXI_DATA; about 5 minutes on 8 cores)

Writes:
  demand.parquet  pickups per (type, date, hour, zone)                    type 0 = yellow, 1 = green
  od.parquet      trips and summed duration per (type, year, daytype, hour, pu, do)   daytype 0 = Mon-Fri, 1 = Sat-Sun
  zones.npz       centroids (feet, NY state plane), borough, name and outline of the 263 zones
  fleet.csv       taxis on the road per (type, year, month), from the TLC monthly report

Cleaning: zones 1-263, duration 1-180 minutes, pickup inside the month of the file. Nothing else is filtered:
a trip is a client that a taxi served, whatever its fare.
"""
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import DATA, N_ZONES, RAW, TYPES


def read_month(path):
    """One raw file -> (demand rows, od rows, rows read, rows kept)."""
    kind = path.name.split("_")[0]
    p = "tpep" if kind == "yellow" else "lpep"
    t = pq.read_table(path, columns=[f"{p}_pickup_datetime", f"{p}_dropoff_datetime", "PULocationID", "DOLocationID"])
    df = t.to_pandas()
    df.columns = ["pu_t", "do_t", "pu", "do"]
    n_read = len(df)
    year, month = map(int, path.stem.split("_")[-1].split("-"))
    start = pd.Timestamp(year, month, 1)
    dur = (df.do_t - df.pu_t).dt.total_seconds() / 60
    keep = (df.pu.between(1, N_ZONES) & df.do.between(1, N_ZONES) & dur.between(1, 180)
            & (df.pu_t >= start) & (df.pu_t < start + pd.offsets.MonthBegin(1)))
    df, dur = df[keep], dur[keep]
    hour = df.pu_t.dt.hour.astype("int8")
    tcode = TYPES.index(kind)

    demand = (pd.DataFrame({"date": df.pu_t.dt.normalize(), "hour": hour, "zone": df.pu.astype("int16")})
              .value_counts().rename("n").reset_index())
    demand.insert(0, "type", np.int8(tcode))

    od = pd.DataFrame({"daytype": (df.pu_t.dt.dayofweek >= 5).astype("int8"), "hour": hour,
                       "pu": df.pu.astype("int16"), "do": df.do.astype("int16"), "dur": dur.astype("float32")})
    od = od.groupby(["daytype", "hour", "pu", "do"], observed=True).dur.agg(["size", "sum"]).reset_index()
    od = od.rename(columns={"size": "n", "sum": "dur_sum"})
    od.insert(0, "year", np.int16(year))
    od.insert(0, "type", np.int8(tcode))
    return demand, od, n_read, int(keep.sum())


def zones():
    """Zone centroids and outlines from the TLC shapefile (EPSG:2263, feet). A zone with several parts keeps them all."""
    import shapefile  # pyshp

    with zipfile.ZipFile(RAW / "taxi_zones.zip") as z:
        names = {n.rsplit(".", 1)[-1]: n for n in z.namelist() if not n.endswith("/")}
        sf = shapefile.Reader(shp=io.BytesIO(z.read(names["shp"])), dbf=io.BytesIO(z.read(names["dbf"])),
                              shx=io.BytesIO(z.read(names["shx"])))
        fields = [f[0] for f in sf.fields[1:]]
        boroughs = sorted({r["borough"] for r in sf.records()})
        name, borough = [""] * N_ZONES, np.zeros(N_ZONES, "int8")
        rings, ring_zone, area_xy = [], [], np.zeros((N_ZONES, 3))  # area-weighted centroid sums
        for sr in sf.iterShapeRecords():
            rec = dict(zip(fields, sr.record))
            i = int(rec["LocationID"]) - 1
            if not 0 <= i < N_ZONES:
                continue
            name[i], borough[i] = rec["zone"], boroughs.index(rec["borough"])
            pts = np.asarray(sr.shape.points, dtype="float64")
            for a, b in zip(sr.shape.parts, list(sr.shape.parts[1:]) + [len(pts)]):
                ring = pts[a:b]
                x, y = ring[:, 0], ring[:, 1]
                cross = x * np.roll(y, -1) - np.roll(x, -1) * y
                area = cross.sum() / 2
                if abs(area) > 0:
                    area_xy[i] += [area, ((x + np.roll(x, -1)) * cross).sum() / 6, ((y + np.roll(y, -1)) * cross).sum() / 6]
                rings.append(ring[:: max(1, len(ring) // 60)].astype("float32"))  # about 60 points per ring is enough to draw
                ring_zone.append(i)
    cx, cy = area_xy[:, 1] / area_xy[:, 0], area_xy[:, 2] / area_xy[:, 0]
    assert np.isfinite(cx).all(), "a zone has no outline"
    offsets = np.cumsum([0] + [len(r) for r in rings])
    return dict(cx=cx, cy=cy, borough=borough, borough_names=np.array(boroughs), name=np.array(name),
                ring_xy=np.concatenate(rings), ring_offsets=offsets, ring_zone=np.array(ring_zone, "int16"))


def fleet():
    """Taxis on the road on average = vehicles per day x hours per vehicle / 24 (TLC monthly report)."""
    r = pd.read_csv(RAW / "tlc_monthly_report.csv", thousands=",")
    r = r[r["License Class"].isin(["Yellow", "Green"])].copy()
    ym = r["Month/Year"].str.split("-", expand=True).astype(int)
    num = lambda c: pd.to_numeric(r[c].astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({"type": (r["License Class"] == "Green").astype(int), "year": ym[0], "month": ym[1],
                        "vehicles_per_day": num("Vehicles Per Day"), "hours_per_vehicle": num("Avg Hours Per Day Per Vehicle"),
                        "trips_per_day": num("Trips Per Day"), "minutes_per_trip": num("Avg Minutes Per Trip")})
    out["on_road"] = out.vehicles_per_day * out.hours_per_vehicle / 24
    out["occupancy"] = out.trips_per_day * out.minutes_per_trip / 60 / (out.vehicles_per_day * out.hours_per_vehicle)
    return out[out.year >= 2022].sort_values(["type", "year", "month"]).dropna()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    files = sorted(p for t in TYPES for p in RAW.glob(f"{t}_tripdata_*.parquet"))
    if not files:
        raise SystemExit(f"No trip files in {RAW}. Run python -m taxi.download first.")
    demand, od, n_read, n_kept = [], [], 0, 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for f, (d, o, a, b) in zip(files, ex.map(read_month, files)):
            demand.append(d), od.append(o)
            n_read, n_kept = n_read + a, n_kept + b
            print(f"{f.name}: {b:,} of {a:,} trips kept")
    demand = pd.concat(demand).groupby(["type", "date", "hour", "zone"], as_index=False).n.sum()
    demand["n"] = demand.n.astype("int32")
    demand.to_parquet(DATA / "demand.parquet", index=False)
    od = pd.concat(od).groupby(["type", "year", "daytype", "hour", "pu", "do"], as_index=False)[["n", "dur_sum"]].sum()
    od["n"] = od.n.astype("int32")
    od["dur_sum"] = od.dur_sum.astype("float32")
    od.to_parquet(DATA / "od.parquet", index=False)
    np.savez_compressed(DATA / "zones.npz", **zones())
    fleet().to_csv(DATA / "fleet.csv", index=False)
    print(f"Kept {n_kept:,} of {n_read:,} trips ({n_kept / n_read:.1%}). demand: {len(demand):,} rows, od: {len(od):,} rows.")


if __name__ == "__main__":
    main()
