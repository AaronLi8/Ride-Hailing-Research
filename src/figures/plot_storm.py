"""The January 2026 snowstorm as a natural experiment.

Snow fell on Sunday 25 January 2026 (8.8 inches in Central Park, the city's
biggest since 2022; state of emergency declared). Trip volume collapsed that
day, then fares ran 23-35% above normal for the rest of the week while the
city dug out in frigid air. Climatology cannot see this; a model fed the
previous few hours can.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["mathtext.default"]="regular"
import matplotlib.pyplot as plt
import config as C

STORM, INK, MUT, BAR, NORM = "#c0392b", "#222222", "#5a5a5a", "#d2d2d2", "#257de0"
A = pd.read_parquet(C.OUT/"app_cells.parquet"); A["date"]=pd.to_datetime(A.date)
A = A[A.n>=20]
d = A.groupby("date").apply(lambda g:(g.mu*g.n).sum()/g.n.sum(), include_groups=False).rename("mu")
v = A.groupby("date").n.sum().rename("trips")
D = pd.concat([d,v],axis=1).reset_index(); D["dow"]=D.date.dt.dayofweek
D["norm"]=D.groupby("dow").mu.transform("median")
D["pct"]=100*(np.exp(D.mu-D["norm"])-1)
W = D[D.date.between("2026-01-20","2026-02-03")].reset_index(drop=True)

# city-wide fare distribution: the storm week against ordinary Tuesdays
raw = pd.read_parquet(C.OUT/"apptrips"/"2026-01.parquet", columns=["date","hour","fare_amount"])
raw["date"]=raw.date.astype(str)
storm = raw.loc[raw.date.isin(["2026-01-27","2026-01-28","2026-01-29"]),"fare_amount"].values
base  = raw.loc[raw.date.isin(["2026-01-06","2026-01-13","2026-01-20"]),"fare_amount"].values

fig = plt.figure(figsize=(13.6, 4.9))
fig.text(.5, .965, "A snowstorm shifts the whole city's fare distribution for four days",
         ha="center", va="top", fontsize=15.5, fontweight="bold", color=INK)
fig.text(.5, .898,
  "Snow fell Sunday 25 January 2026: 8.8 inches in Central Park, the biggest since 2022, state of emergency declared.\n"
  "Trips collapsed that day; then fares ran 23-35% above normal all week while the city dug out.",
  ha="center", va="top", fontsize=10, color=MUT)

ax = fig.add_axes([.055, .145, .46, .63])
col = [STORM if p>12 else ("#9aa0a6" if s else MUT) for p,s in
       zip(W.pct, W.date.astype(str).eq("2026-01-25"))]
ax.bar(range(len(W)), W.pct, color=col, width=.74, zorder=3)
ax.axhline(0, color="#999999", lw=.9, zorder=2)
ax.set_xticks(range(len(W)))
ax.set_xticklabels([f"{r.date.strftime('%a')}\n{r.date.day}" for _,r in W.iterrows()],
                   fontsize=8.2, color=MUT)
ax.set_ylabel("fare level vs the same weekday (%)", fontsize=9.6, color=MUT)
ax.set_title("Daily fare level, 20 Jan - 3 Feb 2026", fontsize=11.6, color=INK, pad=8, loc="left")
i25 = int(W.index[W.date.astype(str)=="2026-01-25"][0])
ax.annotate("snow falls\n(trips at 59% of normal)", xy=(i25, 1.5), xytext=(i25-0.2, 24),
            fontsize=8.8, color=INK, ha="center",
            arrowprops=dict(arrowstyle="->", color=INK, lw=.9))
ax.text(i25+3.2, 37, "the dig-out", fontsize=10, color=STORM, fontweight="bold", ha="center")
ax.set_ylim(-14, 43)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.spines["left"].set_color("#cccccc")
ax.tick_params(colors=MUT, length=0, labelsize=9)
ax.grid(axis="y", color="#ececec", lw=.8, zorder=0); ax.set_axisbelow(True)

ax2 = fig.add_axes([.585, .145, .385, .63])
edg = np.linspace(0, 90, 46)
ax2.hist(np.clip(base,0,90), bins=edg, density=True, color=BAR, edgecolor="white",
         linewidth=.4, zorder=2, label=f"ordinary Tuesdays  (n={len(base):,})")
ax2.hist(np.clip(storm,0,90), bins=edg, density=True, histtype="step", color=STORM,
         linewidth=2.1, zorder=4, label=f"27-29 January  (n={len(storm):,})")
for v_,c,ls in ((np.median(base),MUT,"--"), (np.median(storm),STORM,"-")):
    ax2.axvline(v_, color=c, lw=1.5, ls=ls, zorder=5)
ax2.text(np.median(base)-1.5, ax2.get_ylim()[1]*.80, f"median\n\\${np.median(base):.2f}",
         ha="right", fontsize=9, color=MUT)
ax2.text(np.median(storm)+1.5, ax2.get_ylim()[1]*.80, f"median\n\\${np.median(storm):.2f}",
         ha="left", fontsize=9, color=STORM, fontweight="bold")
ax2.set_xlabel("per-trip fare (\\$)", fontsize=9.6, color=MUT)
ax2.set_ylabel("share of rides", fontsize=9.6, color=MUT)
ax2.set_title("City-wide fare distribution", fontsize=11.6, color=INK, pad=8, loc="left")
ax2.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
for s in ("top","right"): ax2.spines[s].set_visible(False)
ax2.spines["bottom"].set_color("#cccccc"); ax2.spines["left"].set_color("#cccccc")
ax2.tick_params(colors=MUT, length=0, labelsize=9)
ax2.grid(axis="y", color="#ececec", lw=.8, zorder=0); ax2.set_axisbelow(True)

out = C.OUT/"fig"/"storm_january.png"
fig.savefig(out, dpi=150, facecolor="white"); print("wrote", out)
print(f"  ordinary Tuesdays: n={len(base):,}  median ${np.median(base):.2f}  mean ${base.mean():.2f}")
print(f"  27-29 January:     n={len(storm):,}  median ${np.median(storm):.2f}  mean ${storm.mean():.2f}")
print(f"  share over $50: {100*(base>50).mean():.1f}% -> {100*(storm>50).mean():.1f}%")
