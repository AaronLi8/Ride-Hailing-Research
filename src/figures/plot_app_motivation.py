"""Motivating figure (Figure 1): two app-dispatched cells with the SAME mean
per-trip fare and very different fare distributions.

Each panel is ONE zone, ONE hour, ONE real day -- nothing is pooled or
averaged. A model that predicts the mean reports the same number for both.

Single-column version: drawn at the acmart sigconf \columnwidth (241.14pt =
3.335in) so that it is included at width=\columnwidth with NO rescaling and
the point sizes below are the sizes the reader sees. Body text is 9pt.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["mathtext.default"] = "regular"
import matplotlib.pyplot as plt
import config as C, zones as Z

BAR, INK, MUT, HOT = "#d2d2d2", "#222222", "#5a5a5a", "#c0392b"
TAIL = "#fae3dd"            # shading for the > $50 region

# (zone, date, hour) -- chosen for near-equal means, very different tails
PAIR = [(148, "2026-05-17", 0), (161, "2025-12-08", 20)]

try:                                           # normal path
    raw = pd.concat([pd.read_parquet(C.OUT/"apptrips"/f"{d[:7]}.parquet",
                     columns=["zone", "date", "hour", "fare_amount"])
                     for _, d, _ in PAIR], ignore_index=True)
except ImportError:                            # no parquet engine on this box
    # out/fig1_cells.csv holds exactly these two cells, exported from the same
    # out/apptrips/*.parquet files; see src/figures/export_fig1_cells.py.
    raw = pd.read_csv(C.OUT/"fig1_cells.csv")
raw["date"] = pd.to_datetime(raw.date)

V = [raw.loc[(raw.zone == z) & (raw.date == pd.Timestamp(d)) & (raw.hour == h),
             "fare_amount"].values for z, d, h in PAIR]
XMAX, CUT = 85.0, 50.0

COLW = 3.335                                   # acmart sigconf column width, inches
fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.52))
fig.subplots_adjust(top=.787, bottom=.158, left=.088, right=.988, wspace=.13)

for ax, v, (z, d, h) in zip(axes, V, PAIR):
    edg = np.linspace(0, XMAX, 35)   # ~$2.43 bins
    ax.hist(np.clip(v, 0, XMAX), bins=edg, density=True, color=BAR,
            edgecolor="white", linewidth=.35, zorder=2)

    # shaded tail: everything at or above $50, i.e. the region the quoted
    # percentage measures
    ax.axvspan(CUT, XMAX, color=TAIL, zorder=1)
    ax.axvline(CUT, color="#b9705f", lw=.7, zorder=3)

    mn = v.mean()
    ax.axvline(mn, color=HOT, lw=1.2, ls="--", zorder=5)

    top = ax.get_ylim()[1]
    ax.set_ylim(0, top*1.26)
    ax.text(.03, .985, f"mean \\${mn:.2f}", transform=ax.transAxes, color=HOT,
            fontsize=7.9, fontweight="bold", va="top", ha="left", zorder=6,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax.text(.965, .985, f"{100*(v > CUT).mean():.1f}%\nover \\$50",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
            color="#8c3a26", fontweight="bold", linespacing=1.3, zorder=6)

    day = pd.Timestamp(d).strftime("%a %d %b %Y")
    ax.set_title(f"{Z.name(int(z))}\n{day}\n{h:02d}:00, {len(v)} trips",
                 fontsize=8.0, color=INK, pad=3, linespacing=1.4)
    ax.set_xlabel("per-trip fare (\\$)", fontsize=8.0, color=MUT, labelpad=1.5)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_yticks([])
    ax.grid(axis="y", color="#ececec", lw=.6, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUT, length=0, labelsize=7.7, pad=1.5)

axes[0].set_ylabel("share of rides", fontsize=8.0, color=MUT, labelpad=3)

out = C.OUT/"fig"/"app_motivation.png"
fig.savefig(out, dpi=400, facecolor="white"); print("wrote", out)
for v, (z, d, h) in zip(V, PAIR):
    print(f"  {Z.name(int(z)):<20}{d} {h:02d}h  n={len(v):>4}  mean=${v.mean():6.2f}  "
          f"median=${np.median(v):6.2f}  sd=${v.std():5.2f}  "
          f">\\$50={100*(v>CUT).mean():5.1f}%  >\\$80={100*(v>80).mean():4.1f}%")
