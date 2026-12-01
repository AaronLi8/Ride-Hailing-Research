"""How many mixture components do app-dispatched fares actually need?

Fits K = 1, 3, 5, 7 log-normal mixtures to each target cell's own trips and
reports in-sample NLL per trip plus BIC. K=1 is the plain log-normal.
Cached, resumable: re-running continues where it stopped.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.stats import norm
import config as C

KS = (1, 3, 5, 7)
NCELL = 3000                     # random sample of target cells
CACHE = C.OUT/"app_k_sweep.parquet"
RNG = np.random.default_rng(0)

def fit(l, K, iters=250):
    if K == 1:
        return -np.mean(norm.logpdf(l, l.mean(), l.std()) - l)
    w = np.full(K, 1.0/K)
    mu = np.quantile(l, np.linspace(.1, .9, K))
    sd = np.full(K, max(l.std(), .05))
    for _ in range(iters):
        r = w*norm.pdf(l[:,None], mu, sd)
        r /= np.maximum(r.sum(1, keepdims=True), 1e-300)
        nk = np.maximum(r.sum(0), 1e-9)
        w  = nk/len(l); mu = (r*l[:,None]).sum(0)/nk
        sd = np.maximum(np.sqrt(np.maximum((r*(l[:,None]-mu)**2).sum(0)/nk, 1e-6)), .02)
    dens = np.log(np.maximum((w*norm.pdf(l[:,None], mu, sd)).sum(1), 1e-300)) - l
    return -np.mean(dens)

A = pd.read_parquet(C.OUT/"app_cells.parquet")
T = A[A.target].reset_index(drop=True)
idx = RNG.choice(len(T), min(NCELL, len(T)), replace=False)
S = T.iloc[np.sort(idx)].reset_index(drop=True)
done = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame()
seen = set(zip(done.zone, done.date.astype(str), done.hour)) if len(done) else set()
months = sorted({str(d)[:7] for d in S.date})
rows = list(done.to_dict("records"))
t0 = time.time()
for m in months:
    todo = S[S.date.astype(str).str.startswith(m)]
    todo = todo[[k not in seen for k in zip(todo.zone, todo.date.astype(str), todo.hour)]]
    if not len(todo): continue
    raw = pd.read_parquet(C.OUT/"apptrips"/f"{m}.parquet",
                          columns=["zone","date","hour","fare_amount"])
    raw["date"] = pd.to_datetime(raw.date)
    g = raw.groupby(["zone","date","hour"]).groups
    for _, r in todo.iterrows():
        key = (int(r.zone), pd.Timestamp(r.date), int(r.hour))
        if key not in g: continue
        v = raw.loc[g[key], "fare_amount"].values; l = np.log(v); n = len(v)
        rec = dict(zone=int(r.zone), date=str(r.date)[:10], hour=int(r.hour), n=n)
        for K in KS:
            nll = fit(l, K)
            rec[f"nll{K}"] = nll
            rec[f"bic{K}"] = 2*n*nll + (3*K-1)*np.log(n)
        rows.append(rec)
        if time.time()-t0 > 140: break
    pd.DataFrame(rows).to_parquet(CACHE, index=False)
    print(f"  {m}: {len(rows):,} cells done ({time.time()-t0:.0f}s)", flush=True)
    if time.time()-t0 > 140: break
print(f"total cells fitted: {len(rows):,}", flush=True)
