"""Parallel track: extract and clean the APP-DISPATCHED (upfront-priced) trips.

The yellow files carry two pricing regimes:
  payment_type 1/2  street-hail, METERED   -- $3.00+$0.70k lattice, $70 JFK atom
  payment_type 0    app-dispatched, UPFRONT -- no lattice, no atom

From 2026-06 TLC also publishes `request_source`, which names the dispatching
base: HV0003 = Uber, HV0005 = Lyft. Measured on 2026-09, 100% of HV0003/HV0005
trips are payment_type 0, and 93.8% of payment_type 0 trips are HV0003/HV0005.
So payment_type 0 is used as the regime selector across all 15 months, and the
service label is filled in for the months where it is observable.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import config as C

BASES = {"HV0003": "uber", "HV0005": "lyft"}
DST = C.OUT/"apptrips"; DST.mkdir(exist_ok=True)
CL = C.CLEAN
BASE_COLS = ["tpep_pickup_datetime","tpep_dropoff_datetime","PULocationID",
             "DOLocationID","payment_type","fare_amount","tip_amount","trip_distance"]

for m in C.ALL_MONTHS:
    out = DST/f"{m}.parquet"
    if out.exists(): continue
    has_src = "request_source" in pq.ParquetFile(C.RAW/f"yellow_tripdata_{m}.parquet").schema.names
    cols = BASE_COLS + (["request_source"] if has_src else [])
    d = pd.read_parquet(C.RAW/f"yellow_tripdata_{m}.parquet", columns=cols)
    n0 = len(d)
    d = d[d.payment_type == 0]                       # upfront-priced regime
    n1 = len(d)
    dur = (d.tpep_dropoff_datetime - d.tpep_pickup_datetime).dt.total_seconds()
    keep = (d.fare_amount.between(CL["fare_min"], CL["fare_max"])
            & d.trip_distance.between(CL["dist_min"], CL["dist_max"])
            & dur.between(CL["dur_min_s"], CL["dur_max_s"])
            & d.PULocationID.between(CL["zone_min"], CL["zone_max"])
            & (d.tpep_pickup_datetime.dt.strftime("%Y-%m") == m))
    d = d[keep]
    svc = (d.request_source.map(BASES).fillna("other") if has_src
           else pd.Series("unknown", index=d.index))
    t = pd.DataFrame({
        "pickup_ts": d.tpep_pickup_datetime.values,
        "service":   svc.values,
        "zone":      d.PULocationID.values.astype(np.int16),
        "do_zone":   d.DOLocationID.values.astype(np.int16),
        "date":      d.tpep_pickup_datetime.dt.date.values,
        "hour":      d.tpep_pickup_datetime.dt.hour.values.astype(np.int8),
        "dow":       d.tpep_pickup_datetime.dt.dayofweek.values.astype(np.int8),
        "dur_s":     dur[keep].values.astype(np.int32),
        "fare_amount":   d.fare_amount.values.astype(np.float32),
        "tip_amount":    d.tip_amount.values.astype(np.float32),
        "trip_distance": d.trip_distance.values.astype(np.float32)})
    t.to_parquet(out, index=False)
    print(f"  {m}: {n0:>9,} rows -> {n1:>9,} upfront -> {len(t):>9,} kept"
          f"   service label: {'yes' if has_src else 'n/a'}", flush=True)
print("done", flush=True)
