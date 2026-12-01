"""What decides whether the predictor or climatology wins a cell?"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, config as C

R = pd.read_parquet(C.OUT/"app_k5_percell.parquet")
R["date"] = pd.to_datetime(R.date)
A = pd.read_parquet(C.OUT/"app_cells.parquet")[["zone","date","hour","dow","mu","sigma","n"]]
A["date"] = pd.to_datetime(A.date)
mo = A.date.dt.strftime("%Y-%m")

# slot climatology of the LEVEL, from the same 9 training months
S = (A[mo.isin(C.TRAIN_MONTHS[:9]) & (A.n>=20)]
     .groupby(["zone","dow","hour"], as_index=False)
     .agg(mu_slot=("mu","mean"), sd_slot=("mu","std"), days=("mu","size")))
R = R.merge(A[["zone","date","hour","dow","mu","sigma"]], on=["zone","date","hour"])
R = R.merge(S, on=["zone","dow","hour"], how="left")
R["dev"] = (R.mu - R.mu_slot).abs()              # how unusual this cell is
# was the previous hour also unusual? (persistence)
P = A[["zone","date","hour","mu"]].copy(); P["hour"] += 1
P = P.rename(columns={"mu":"mu_prev"})
R = R.merge(P, on=["zone","date","hour"], how="left")
R["dev_prev"] = (R.mu_prev - R.mu_slot).abs()
R = R[R.dev.notna()]
T = R.n.sum()
print(f"{len(R):,} test cells with a slot climatology\n")

def band(col, qs, lab):
    b = pd.qcut(R[col], qs, duplicates="drop")
    print(f"{lab:<34}{'cells':>7}{'pred':>9}{'clim':>9}{'gap':>9}{'pred wins':>11}")
    for k, g in R.groupby(b, observed=True):
        t = g.n.sum()
        print(f"  {str(k):<32}{len(g):>7}{g.pred.sum()/t:>9.4f}{g.clim.sum()/t:>9.4f}"
              f"{(g.clim.sum()-g.pred.sum())/t:>+9.4f}{100*(g.pred<g.clim).mean():>10.0f}%")
    print()

band("dev", 5, "by |cell level - slot average|")
band("n", 4, "by cell size (trips)")
band("sd_slot", 4, "by how variable the slot is")

print("persistence: does an unusual previous hour predict an unusual cell?")
s = R.dev_prev.notna()
print(f"  corr(dev, dev_prev) = {R.loc[s,'dev'].corr(R.loc[s,'dev_prev']):.3f}")
print(f"  corr(cell mu, prev-hour mu) = {R.loc[s,'mu'].corr(R.loc[s,'mu_prev']):.3f}")
hi = R[s & (R.dev_prev > R.dev_prev.quantile(.8))]
lo = R[s & (R.dev_prev < R.dev_prev.quantile(.2))]
for lab,g in (("previous hour unusual (top 20%)",hi),("previous hour typical (bottom 20%)",lo)):
    t=g.n.sum()
    print(f"  {lab:<36} gap {(g.clim.sum()-g.pred.sum())/t:+.4f}   "
          f"pred wins {100*(g.pred<g.clim).mean():.0f}%")
