"""Climatology baseline for the app-dispatched track.

For each (zone, day-of-week, hour) slot, pool the 24-bin fare histogram over
the TRAINING span, fit a K-component log-normal mixture to that pooled
histogram, and use it as the predicted distribution for every test cell in
that slot. No features, no per-hour updating -- just "what this slot usually
looks like". Scored cell by cell on held-out test data.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import norm
import config as C

NB = 24
ET = np.load(C.OUT/"app_target_edges.npy"); LE = np.log(ET)
MID = (LE[:-1]+LE[1:])/2                 # bin midpoints on log-fare
import os as _os
KS = tuple(int(v) for v in _os.environ.get("KLIST","1,3,5,7,9,11,13").split(","))
MIN_TRAIN = 200                          # trips needed before a slot gets its own fit

D = pd.read_parquet(C.OUT/"app_features.parquet")
TC = [f"t{j}" for j in range(NB)]
CNT = D[TC].values.astype(float)
D = D[(CNT.sum(1) >= 12) & D.target].reset_index(drop=True)
CNT = D[TC].values.astype(float)
print(f"{len(D):,} scorable target cells", flush=True)

import os
HIST = os.environ.get("HIST","12")              # months of history: 12 or 9
istr = (D.split.isin(["train","val"]) if HIST=="12" else (D.split=="train")).values
iste = (D.split == "test").values
print(f"  climatology on {HIST} months: fitted on {istr.sum():,} cells, "
      f"scored on {iste.sum():,}", flush=True)

def fit_binned(h, K, iters=400):
    """EM for a K-component normal mixture on log-fare, from binned counts."""
    h = np.maximum(h, 0)
    if h.sum() < 1: return None
    if K == 1:
        mu = (h*MID).sum()/h.sum()
        sd = max(np.sqrt((h*(MID-mu)**2).sum()/h.sum()), .02)
        return np.array([1.0]), np.array([mu]), np.array([sd])
    w = np.full(K, 1.0/K)
    cw = np.cumsum(h)/h.sum()
    mu = np.interp(np.linspace(.1,.9,K), cw, MID)
    sd = np.full(K, max(np.sqrt((h*(MID-(h*MID).sum()/h.sum())**2).sum()/h.sum()), .05))
    for _ in range(iters):
        r = w*norm.pdf(MID[:,None], mu, sd)
        r /= np.maximum(r.sum(1, keepdims=True), 1e-300)
        rw = r*h[:,None]
        nk = np.maximum(rw.sum(0), 1e-9)
        w = nk/nk.sum(); mu = (rw*MID[:,None]).sum(0)/nk
        sd = np.maximum(np.sqrt((rw*(MID[:,None]-mu)**2).sum(0)/nk), .02)
    return w, mu, sd

def binprob(w, mu, sd):
    F = norm.cdf(LE[None,:], mu[:,None], sd[:,None])
    p = (w[:,None]*np.diff(F, axis=1)).sum(0)
    return np.maximum(p, 1e-12)/np.maximum(p.sum(), 1e-12)

# pooled training histogram per (zone,dow,hour), with fallbacks
key = list(zip(D.zone[istr], D.dow[istr], D.hour[istr]))
H = {}
for k, row in zip(key, CNT[istr]):
    H[k] = H.get(k, 0) + row
H2 = {}                                   # fallback: (zone,hour), any day
for (z,dw,h_), v in H.items():
    H2[(z,h_)] = H2.get((z,h_), 0) + v
HG = sum(H.values())                      # global fallback

res = {}
for K in KS:
    fits = {k: fit_binned(v, K) for k, v in H.items() if v.sum() >= MIN_TRAIN}
    fits2 = {k: fit_binned(v, K) for k, v in H2.items() if v.sum() >= MIN_TRAIN}
    gl = fit_binned(HG, K)
    P = {k: binprob(*f) for k, f in fits.items()}
    P2 = {k: binprob(*f) for k, f in fits2.items()}
    PG = binprob(*gl)
    num = den = 0.0; used = dict(slot=0, zone_hour=0, glob=0)
    for (z,dw,h_), c in zip(zip(D.zone[iste], D.dow[iste], D.hour[iste]), CNT[iste]):
        p = P.get((z,dw,h_))
        if p is None:
            p = P2.get((z,h_)); used["zone_hour" if p is not None else "glob"] += 1
            if p is None: p = PG
        else: used["slot"] += 1
        num += -(c*np.log(p)).sum(); den += c.sum()
    res[K] = num/den
    print(f"  K={K:>2}  climatology test NLL {res[K]:.4f}   "
          f"(own slot {100*used['slot']/iste.sum():.0f}%, zone-hour {100*used['zone_hour']/iste.sum():.0f}%, "
          f"global {100*used['glob']/iste.sum():.0f}%)", flush=True)
# merge with anything already computed for other K, rather than overwriting
dst = C.OUT/f"app_climatology_{HIST}m.csv"
new = pd.DataFrame({"K":list(res), "clim_test":[res[k] for k in res]})
if dst.exists():
    new = (pd.concat([pd.read_csv(dst), new])
             .drop_duplicates("K", keep="last").sort_values("K"))
new.to_csv(dst, index=False)
