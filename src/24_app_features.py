"""Features and target grid for the app-dispatched prediction track.

Mirrors the street-hail pipeline (14/15) but on upfront-priced trips:
  - a 10-bin fare histogram per (zone,date,hour), for ALL cells
  - lags 1-4 of the own zone and of the neighbour average
  - a 24-bin log-spaced target grid (no $70 atom needed here)
Feature rows come from every cell; only TARGET cells (n>=50) are scored.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import config as C

NB_F, NB_T = 10, 24
LAGS, NLAG = (1,2,3,4), 4

# fare range from a sample, so we never hold all 12.5M rows at once
samp = np.concatenate([pd.read_parquet(C.OUT/"apptrips"/f"{m}.parquet",
          columns=["fare_amount"]).fare_amount.values[::7] for m in C.ALL_MONTHS])
q = np.quantile(samp, [0.002, 0.998]); del samp
EF = np.exp(np.linspace(np.log(q[0]), np.log(q[1]), NB_F+1))
ET = np.exp(np.linspace(np.log(q[0]), np.log(q[1]), NB_T+1))
np.save(C.OUT/"app_target_edges.npy", ET)
print(f"feature bins ${EF[0]:.2f}-${EF[-1]:.2f}, target grid {NB_T} bins", flush=True)

parts = []
for m in C.ALL_MONTHS:
    A = pd.read_parquet(C.OUT/"apptrips"/f"{m}.parquet",
                        columns=["zone","date","hour","fare_amount"])
    A["date"] = pd.to_datetime(A.date)
    bf = np.clip(np.searchsorted(EF, A.fare_amount.values, "right")-1, 0, NB_F-1)
    bt = np.clip(np.searchsorted(ET, A.fare_amount.values, "right")-1, 0, NB_T-1)
    b = pd.DataFrame({"zone":A.zone.values,"date":A.date.values,"hour":A.hour.values})
    for j in range(NB_F): b[f"b{j}"] = (bf==j).astype(np.int32)
    for j in range(NB_T): b[f"t{j}"] = (bt==j).astype(np.int32)
    parts.append(b.groupby(["zone","date","hour"], as_index=False).sum())
    del A, b, bf, bt
G = pd.concat(parts, ignore_index=True); del parts
for c in G.columns:
    if c.startswith(("b","t")): G[c] = G[c].astype(np.float32)
G["n"] = G[[f"b{j}" for j in range(NB_F)]].sum(1)
BC = [f"b{j}" for j in range(NB_F)]
G[BC] = G[BC].values/np.maximum(G.n.values[:,None],1)      # shares, not counts
G["lgn"] = np.log(np.maximum(G.n.values,1))
print(f"{len(G):,} cell-hours", flush=True)

# neighbour average: the 6 nearest zones
NBR = pd.read_parquet(C.OUT/"geo_neighbors.parquet").sort_values(["zone","dist"])
NBR = NBR.groupby("zone").head(6)[["zone","nbr"]]
NB2 = NBR.rename(columns={"zone":"z0","nbr":"zone"})
src = G[["zone","date","hour"]+BC+["lgn"]]
nb_parts = []
for m in C.ALL_MONTHS:                       # month by month: the join fans out 6x
    chunk = src[src.date.dt.strftime("%Y-%m") == m]
    j = chunk.merge(NB2, on="zone")
    nb_parts.append(j.groupby(["z0","date","hour"], as_index=False)[BC+["lgn"]].mean())
    del chunk, j
nb = pd.concat(nb_parts, ignore_index=True).rename(columns={"z0":"zone"})
del nb_parts, src
print(f"neighbour rows: {len(nb):,}", flush=True)

out = G[["zone","date","hour","n"]+[f"t{j}" for j in range(NB_T)]].copy()
for L in LAGS:
    s = G[["zone","date","hour"]+BC+["lgn"]].copy(); s["hour"] = s.hour + L
    out = out.merge(s.rename(columns={**{c:f"o{c}_l{L}" for c in BC},"lgn":f"olgn_l{L}"}),
                    on=["zone","date","hour"], how="left")
    out[f"ohas_l{L}"] = out[f"ob0_l{L}"].notna().astype(np.int8)
    s2 = nb.copy(); s2["hour"] = s2.hour + L
    out = out.merge(s2.rename(columns={**{c:f"n{c}_l{L}" for c in BC},"lgn":f"nlgn_l{L}"}),
                    on=["zone","date","hour"], how="left")
    out[f"nhas_l{L}"] = out[f"nb0_l{L}"].notna().astype(np.int8)
out["dow"] = out.date.dt.dayofweek.astype(np.int8)
out["dt"]  = C.day_type(out.dow.values)
out["target"] = out.n >= 50
mo = out.date.dt.strftime("%Y-%m")
out["split"] = np.where(mo.isin(C.TEST_MONTHS), "test",
                 np.where(mo.isin(C.TRAIN_MONTHS[-3:]), "val", "train"))
out.to_parquet(C.OUT/"app_features.parquet", index=False)
FE = ([f"o{c}_l{L}" for L in LAGS for c in BC]+[f"olgn_l{L}" for L in LAGS]
     +[f"ohas_l{L}" for L in LAGS]
     +[f"n{c}_l{L}" for L in LAGS for c in BC]+[f"nlgn_l{L}" for L in LAGS]
     +[f"nhas_l{L}" for L in LAGS]+["hour","dt"])
print(f"{len(FE)} features")
print(out[out.target].groupby("split").size().to_string())
print(f"own-lag1 coverage on target cells: {100*out.loc[out.target,'ohas_l1'].mean():.1f}%"
      f"   neighbour-lag1: {100*out.loc[out.target,'nhas_l1'].mean():.1f}%")
