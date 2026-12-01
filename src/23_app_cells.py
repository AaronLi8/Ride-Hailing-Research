"""Aggregate the app-dispatched trips to (zone, date, hour) cells and split
them into TARGET cells (enough trips to be a prediction target) and
NON-TARGET cells (too thin to predict, but still usable as features).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import config as C

MIN_TRIPS = 50          # a cell is predictable only if it carries this many trips

A = pd.concat([pd.read_parquet(C.OUT/"apptrips"/f"{m}.parquet",
               columns=["zone","date","hour","dow","fare_amount","service"])
               for m in C.ALL_MONTHS], ignore_index=True)
A["date"] = pd.to_datetime(A.date)
print(f"{len(A):,} cleaned app-dispatched trips, "
      f"{A.date.min().date()} to {A.date.max().date()}\n")

A["lg"] = np.log(A.fare_amount)
cells = A.groupby(["zone","date","hour"], as_index=False).agg(
    n=("fare_amount","size"), mean=("fare_amount","mean"),
    med=("fare_amount","median"), lg=("lg","sum"), lg2=("lg",lambda s:(s**2).sum()))
cells["dow"] = cells.date.dt.dayofweek.astype(np.int8)
cells["dt"]  = C.day_type(cells.dow.values)
cells["mu"]  = cells.lg/cells.n
cells["sigma"] = np.sqrt(np.maximum(cells.lg2/cells.n - cells.mu**2, 0))
cells["target"] = cells.n >= MIN_TRIPS
cells.to_parquet(C.OUT/"app_cells.parquet", index=False)

tg = cells[cells.target]
print(f"{'':30}{'cells':>12}{'trips':>14}{'share of trips':>16}")
for lab, s in (("TARGET  (n>=50)", cells.target), ("non-target (n<50)", ~cells.target)):
    print(f"{lab:<30}{s.sum():>12,}{int(cells.n[s].sum()):>14,}"
          f"{100*cells.n[s].sum()/cells.n.sum():>15.1f}%")
print(f"\ntarget cells cover {tg.zone.nunique()} zones and {tg.hour.nunique()} hours")
print(f"median trips in a target cell: {int(tg.n.median())}   q90: {int(tg.n.quantile(.9))}"
      f"   max: {int(tg.n.max())}")

# which (zone,hour) slots are usually predictable?
slot = cells.groupby(["zone","hour"]).agg(days=("n","size"), med_n=("n","median"),
                                          hit=("target","mean")).reset_index()
good = slot[slot.hit >= 0.5]
print(f"\n(zone,hour) slots that clear 50 trips on at least half their days: "
      f"{len(good):,} of {len(slot):,}")
print(f"  covering {good.zone.nunique()} zones")
slot.to_parquet(C.OUT/"app_slots.parquet", index=False)
print("\ntop 12 slots by median trips:")
import zones as Z
for _,r in good.nlargest(12,"med_n").iterrows():
    print(f"   {Z.name(int(r.zone))[:30]:<32} hour {int(r.hour):02d}   "
          f"median {int(r.med_n):>4} trips/day   predictable on {100*r.hit:.0f}% of days")
