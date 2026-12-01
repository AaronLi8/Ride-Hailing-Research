"""Figure 5: the January 2026 snowstorm, as a photograph and as one cell.

Single column (\columnwidth), two panels side by side.

Left   a press photograph from the storm (credited in the figure caption).
Right  the storm-window cell where the K=5 predictor's distribution and the
       K=5 climatology differ most, among cells that have their own
       (zone, day-type, hour) climatology fit and at least 100 trips.

Both curves are the CONTINUOUS mixture densities the models emit, drawn the
same way as Figure 3 (plot_app_wins.py) -- not the 24-bin discretisation
used for scoring. For a mixture on log-fare the density in fare space is
    f(x) = (1/x) * sum_c w_c * Normal(log x ; mu_c, sd_c)

Inputs, written by the case-study pipeline:
  out/tmp/cs/mix_k5.npz      mixture parameters for both models
  out/tmp/cs/cell_fares.npy  the cell's raw per-trip fares

NOTE January 2026 falls inside the training span, so this is an in-sample
illustration of mechanism, not a held-out result. The caption says so.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import config as C, zones as Z

PRED, CLIM, BAR, INK, MUT = "#2e8b57", "#7b3fa0", "#d2d2d2", "#222222", "#5a5a5a"
PHOTO = C.ROOT/"data"/("a-taxi-driver-gets-out-of-his-car-after-it-becomes-stuck"
                       "-in-the-snow-at-columbus-circle-on-jan-25-2026.jpg.avif")
CROP = (223, 120, 1035, 700)        # taxi, driver and plough; drops empty sky
XMAX = 130.0

d = np.load(C.OUT/"tmp"/"cs"/"mix_k5.npz")
v = np.load(C.OUT/"tmp"/"cs"/"cell_fares.npy")
zone, hour = int(d["zone"]), int(d["hour"])
day = np.datetime64(int(d["date"]), "ns").astype("datetime64[D]")

def dens(x, w, mu, sd):
    """Log-normal mixture density in fare space."""
    z = (np.log(x)[:, None] - mu[None, :])/sd[None, :]
    return ((w[None, :]*np.exp(-.5*z**2)/(sd[None, :]*np.sqrt(2*np.pi))).sum(1))/x

COLW = 3.335                        # \columnwidth of acmart sigconf, inches
fig = plt.figure(figsize=(COLW, 1.42))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.46], wspace=.26,
                      left=.015, right=.985, top=.875, bottom=.215)

# ---------------------------------------------------------------- photograph
ax = fig.add_subplot(gs[0, 0])
ax.imshow(Image.open(PHOTO).convert("RGB").crop(CROP))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color("#cccccc")
ax.set_title("Columbus Circle, 25 Jan", fontsize=6.3, color=INK, pad=2.5)

# ------------------------------------------------------------- distributions
ax = fig.add_subplot(gs[0, 1])
ax.hist(np.clip(v, 0, XMAX), bins=np.linspace(0, XMAX, 27), density=True,
        color=BAR, edgecolor="white", linewidth=.25, zorder=2)
xs = np.linspace(1.0, XMAX, 700)
ax.plot(xs, dens(xs, d["cw"], d["cmu"], d["csd"]), color=CLIM, lw=1.15,
        zorder=3, label="climatology")
ax.plot(xs, dens(xs, d["pw"], d["pmu"], d["psd"]), color=PRED, lw=1.3,
        zorder=4, label="predictor")
ax.set_xlim(0, XMAX)
ax.set_ylim(0, ax.get_ylim()[1]*1.30)      # headroom so the legend clears the curves
ax.set_xticks([0, 50, 100])
ax.set_xticklabels(["\\$0", "\\$50", "\\$100"])
ax.set_xlabel("per-trip fare", fontsize=6.3, color=MUT, labelpad=1.0)
ax.set_ylabel("share", fontsize=6.3, color=MUT, labelpad=2)
ax.set_yticks([])
dstr = day.astype(object).strftime("%a %d %b")
ax.set_title(f"{Z.name(zone)}, {dstr}, {len(v)} trips",
             fontsize=6.3, color=INK, pad=2.5)
ax.legend(frameon=False, fontsize=6.0, labelcolor=INK, loc="upper left",
          handlelength=1.0, borderpad=.0, labelspacing=.18, borderaxespad=.15)
ax.grid(axis="y", color="#ececec", lw=.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=MUT, length=0, labelsize=6.0, pad=1.0)

out = C.OUT/"fig"/"storm_cell.png"
fig.savefig(out, dpi=400, facecolor="white"); print("wrote", out)
print(f"  {Z.name(zone)} {day} {hour:02d}:00  n={len(v)}  "
      f"mean \\${v.mean():.2f}  {100*(v>50).mean():.1f}% over \\$50")
