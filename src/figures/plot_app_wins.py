"""The eight cells where the DNN+MDN (K=5) beats 9-month climatology (K=5)
by the most, one cell per zone, drawn as a 2x4 grid."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["mathtext.default"]="regular"
import matplotlib.pyplot as plt
try:
    from scipy.stats import norm
except ImportError:                       # only norm.pdf is used
    class norm:
        @staticmethod
        def pdf(x, loc=0.0, scale=1.0):
            z = (np.asarray(x)-loc)/scale
            return np.exp(-.5*z*z)/(scale*np.sqrt(2*np.pi))
import config as C, zones as Z

PRED, CLIM, BAR, INK, MUT = "#2e8b57", "#7b3fa0", "#d2d2d2", "#222222", "#5a5a5a"
def _pq(path, columns=None):
    try:
        return pd.read_parquet(path, columns=columns)
    except ImportError:                   # no pyarrow/fastparquet
        import minipq
        md = minipq.footer(path)
        names = columns or ['.'.join(c[3][3]) for c in md[4][0][1]]
        d = {}
        for n in names:
            v = minipq.read_all(path, md, n)
            if v and isinstance(v[0], (bytes, bytearray)):   # BYTE_ARRAY -> str
                v = [x.decode() if isinstance(x, (bytes, bytearray)) else x for x in v]
            d[n] = v
        return pd.DataFrame(d)

R = _pq(C.OUT/"app_k5_percell.parquet")
R = R[R.n >= 80]
pick, used = [], set()
for _, r in R.sort_values("gap", ascending=False).iterrows():
    if r.zone in used: continue
    used.add(r.zone); pick.append(r)
    if len(pick) == 8: break

months = sorted({r.date[:7] for r in pick})
raw = pd.concat([_pq(C.OUT/"apptrips"/f"{m}.parquet",
                 columns=["zone","date","hour","fare_amount"]) for m in months],
                ignore_index=True)
# apptrips stores date as INT32 days since the epoch
if np.issubdtype(raw.date.dtype, np.number):
    raw["date"] = pd.to_datetime(raw.date, unit="D").dt.strftime("%Y-%m-%d")
raw["date"] = raw.date.astype(str)
def dens(xs, w, mu, sd):
    w=np.array([float(x) for x in w.split("|")]); mu=np.array([float(x) for x in mu.split("|")])
    sd=np.array([float(x) for x in sd.split("|")])
    return sum(w[j]*norm.pdf(np.log(xs), mu[j], sd[j]) for j in range(len(w)))/xs

fig, axgrid = plt.subplots(2, 4, figsize=(18.6, 7.6))
fig.subplots_adjust(top=.925, bottom=.075, left=.045, right=.99,
                    wspace=.22, hspace=.42)
axes = axgrid.ravel()

for ax, r in zip(axes, pick):
    v = raw.loc[(raw.zone==r.zone)&(raw.date==r.date)&(raw.hour==r.hour),"fare_amount"].values
    xmax = float(np.quantile(v, .99))*1.2
    ax.hist(np.clip(v,0,xmax), bins=np.linspace(0,xmax,26), density=True, color=BAR,
            edgecolor="white", linewidth=.5, zorder=2)
    xs = np.linspace(.5, xmax, 700)
    ax.plot(xs, dens(xs, r.cw, r.cmu, r.csd), color=CLIM, lw=2.0, zorder=3)
    ax.plot(xs, dens(xs, r.pw, r.pmu, r.psd), color=PRED, lw=2.3, zorder=4)
    d = pd.Timestamp(r.date)
    ax.set_title(f"{Z.name(int(r.zone))[:24]}\n{r.date} ({d.strftime('%a')}), "
                 f"{int(r.hour):02d}:00   {int(r.n)} trips", fontsize=11, color=INK, pad=7)
    ax.text(.97, .93, f"gap {r.gap:+.2f} nats", transform=ax.transAxes, ha="right",
            va="top", fontsize=10.6, color=PRED, fontweight="bold")
    ax.set_xlabel("per-trip fare (\\$)", fontsize=9.6, color=MUT); ax.set_xlim(0, xmax)
    ax.grid(axis="y", color="#ececec", lw=.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUT, length=0, labelsize=9)
for ax in axgrid[:, 0]:
    ax.set_ylabel("share of rides", fontsize=9.6, color=MUT)
axes[0].plot([],[], color=PRED, lw=2.3, label="predicted (last 4 hours)")
axes[0].plot([],[], color=CLIM, lw=2.0, label="climatology (9 months)")
axes[0].legend(frameon=False, fontsize=9.3, labelcolor=INK, loc="upper left")
out = C.OUT/"fig"/"app_wins.png"
fig.savefig(out, dpi=150, facecolor="white"); print("wrote", out)
for r in pick:
    v = raw.loc[(raw.zone==r.zone)&(raw.date==r.date)&(raw.hour==r.hour),"fare_amount"].values
    print(f"  {Z.name(int(r.zone))[:22]:<24}{r.date} {int(r.hour):02d}h n={int(r.n):>4} "
          f"gap {r.gap:+.3f}  median ${np.median(v):.2f}  mean ${v.mean():.2f}")
