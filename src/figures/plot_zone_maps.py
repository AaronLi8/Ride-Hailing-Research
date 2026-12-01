"""Two maps of NYC's taxi zones.

  out/fig/zones_map.png    every zone, outlined, coloured by borough
  out/fig/zones_trips.png  the same zones, shaded by app-dispatched trip count

Needs TLC's zone shapefile, which is NOT in the repo (it is not published with
the trip records). Download and unpack it once:

    mkdir -p data/raw/taxi_zones && cd data/raw/taxi_zones
    curl -O https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
    unzip taxi_zones.zip

The shapefile is in EPSG:2263 (NY State Plane Long Island, feet), a projected
CRS, so x/y are plotted directly with equal aspect; no reprojection needed.

Trip counts are the cleaned app-dispatched study set in out/apptrips/, i.e.
the same 12,559,548 trips the paper reports -- not all yellow-taxi trips.
"""
import sys, pathlib, collections
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe
import config as C
import shapefile_min as shp

COLW = 3.335                       # acmart sigconf \columnwidth, inches
INK, MUT = "#222222", "#5a5a5a"
EDGE, EMPTY = "#ffffff", "#ebebeb"
BORO_COL = {"Manhattan": "#2166ac", "Queens": "#4393c3", "Brooklyn": "#92c5de",
            "Bronx": "#f4a582", "Staten Island": "#d6604d", "EWR": "#999999"}

import os
# TAXI_ZONES_BASE overrides the location (path without extension); used by
# the self-test in src/figures/selftest_shapefile_min.py.
BASE = pathlib.Path(os.environ.get("TAXI_ZONES_BASE",
                                   C.RAW / "taxi_zones" / "taxi_zones"))
if not (BASE.with_suffix(".shp")).exists():
    sys.exit(f"missing shapefile: {BASE}.shp\n"
             f"Download it first -- see the comment at the top of this file.")

shapes, attrs = shp.read(BASE)
LOC = next(k for k in attrs[0] if k.lower() == "locationid")
BOR = next((k for k in attrs[0] if k.lower() == "borough"), None)


def trips_by_zone():
    """zone id -> cleaned app-dispatched trips, over all months on disk."""
    files = sorted((C.OUT / "apptrips").glob("*.parquet"))
    if not files:
        sys.exit("no out/apptrips/*.parquet -- run src/22_build_app_trips.py first")
    c = collections.Counter()
    try:
        import pandas as pd
        for f in files:
            c.update(pd.read_parquet(f, columns=["zone"]).zone.tolist())
    except ImportError:                       # no parquet engine: pure-python path
        import minipq
        for f in files:
            md = minipq.footer(f)
            c.update(minipq.read_all(f, md, "zone"))
    return c



def area_centroid(rings):
    """Shoelace area-weighted centroid of one zone; None for degenerate rings."""
    A = cx = cy = 0.0
    for r in rings:
        for i in range(len(r)):
            x0, y0 = r[i]; x1, y1 = r[(i+1) % len(r)]
            cr = x0*y1 - x1*y0
            A += cr; cx += (x0+x1)*cr; cy += (y0+y1)*cr
    return None if A == 0 else (cx/(3*A), cy/(3*A), abs(A)/2)


# Borough labels sit at the area-weighted centroid of the borough's zones,
# except where that lands somewhere unreadable. Manhattan is a narrow strip,
# so its label goes in the open water to the west; Newark Airport is one
# small detached polygon, so its label goes to its left. Coordinates are
# EPSG:2263 feet. ha = horizontal alignment.
LABEL_FIX = {"Manhattan": (980000, 232000, "right"),
             "EWR":       (936500, 200500, "center")}

# Manhattan's label cannot sit on the island (too narrow at this size), so it
# goes in the open water west of it with a leader line to the shoreline point
# at (986461, 222021), the westernmost Manhattan vertex in that latitude band.
MAN_LEADER = ((981500, 231000), (986461, 222021))


def label_boroughs(ax):
    acc = {}
    for rings, a in zip(shapes, attrs):
        c = area_centroid(rings)
        if not c:
            continue
        b = (a.get(BOR) or "").strip()
        x, y, ar = c
        sx, sy, sa = acc.get(b, (0.0, 0.0, 0.0))
        acc[b] = (sx + x*ar, sy + y*ar, sa + ar)
    for b, (sx, sy, sa) in acc.items():
        if sa == 0:
            continue
        x, y, ha = LABEL_FIX.get(b, (sx/sa, sy/sa, "center"))
        small = (b == "EWR")
        ax.text(x, y, "Newark Airport" if small else b, ha=ha,
                va="bottom" if small else "center",
                fontsize=6.0 if small else 7.6, color=INK,
                fontweight="normal" if small else "bold", zorder=6,
                path_effects=[pe.withStroke(linewidth=2.1, foreground="white")])
    (lx, ly), (tx, ty) = MAN_LEADER
    ax.plot([lx, tx], [ly, ty], color=INK, lw=.55, zorder=5,
            solid_capstyle="round")


def patches(ax, facecolors):
    """facecolors: index-aligned list, one colour per shapefile record."""
    for rings, fc in zip(shapes, facecolors):
        if not rings:
            continue
        verts, codes = [], []
        for r in rings:
            verts.extend(r + [r[0]])
            codes.extend([Path.MOVETO] + [Path.LINETO]*(len(r)-1) + [Path.CLOSEPOLY])
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=fc,
                               edgecolor=EDGE, linewidth=.18, zorder=2))
    pts = [p for rings in shapes for r in rings for p in r]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = (max(xs)-min(xs))*.02, (max(ys)-min(ys))*.02
    ax.set_xlim(min(xs)-mx, max(xs)+mx); ax.set_ylim(min(ys)-my, max(ys)+my)
    ax.set_aspect("equal"); ax.axis("off")


# ---------------------------------------------------------- figure A: zones
fig, ax = plt.subplots(figsize=(COLW, COLW*1.02))
fig.subplots_adjust(left=.01, right=.99, top=.995, bottom=.065)
patches(ax, [BORO_COL.get((a.get(BOR) or "").strip(), "#cccccc") for a in attrs])
seen = [b for b in BORO_COL if any((a.get(BOR) or "").strip() == b for a in attrs)]
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BORO_COL[b], ec="none") for b in seen],
          labels=seen, loc="upper left", frameon=False, fontsize=6.8,
          labelcolor=INK, handlelength=1.0, handleheight=1.0,
          borderpad=.1, labelspacing=.32, borderaxespad=.2)
out_a = C.OUT / "fig" / "zones_map.png"
fig.savefig(out_a, dpi=400, facecolor="white"); plt.close(fig)
print("wrote", out_a, f"({sum(1 for s in shapes if s)} zones drawn)")

# ------------------------------------------------- figure B: trip choropleth
cnt = trips_by_zone()
vals = [cnt.get(int(a[LOC]), 0) for a in attrs]
pos = [v for v in vals if v > 0]
norm = LogNorm(vmin=max(1, min(pos)), vmax=max(pos))
cmap = plt.get_cmap("YlOrRd")

fig, ax = plt.subplots(figsize=(COLW, COLW*1.02))
fig.subplots_adjust(left=.01, right=.99, top=.995, bottom=.115)
patches(ax, [cmap(norm(v)) if v > 0 else EMPTY for v in vals])
label_boroughs(ax)
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                  orientation="horizontal", fraction=.040, pad=.015, aspect=34)
cb.set_label("app-dispatched trips per zone, Jul 2025\u2013Sep 2026",
             fontsize=7.2, color=MUT, labelpad=2)
cb.ax.tick_params(labelsize=7.0, colors=MUT, length=2, pad=1.5)
cb.outline.set_visible(False)
out_b = C.OUT / "fig" / "zones_trips.png"
fig.savefig(out_b, dpi=400, facecolor="white"); plt.close(fig)
print("wrote", out_b, f"({sum(vals):,} trips over {sum(1 for v in vals if v)} zones)")

top = sorted(((v, (a.get("zone") or a[LOC])) for v, a in zip(vals, attrs)), reverse=True)[:8]
print("  busiest:", ", ".join(f"{z} {v:,}" for v, z in top))
