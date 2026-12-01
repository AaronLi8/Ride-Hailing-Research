"""Figure 2: the framework, end to end.

(a) features  (b) network  (c) mixture parameters  (d) density and loss.
Panels correspond to Sections 3.2, 3.3, 3.1 and 3.4 respectively.

Everything shown is real: the feature histograms, the emitted mixture and
the observed fares are those of one actual cell (Midtown East, Thu 29 Jan
2026, 21:00 -- the cell of Figure 5), read from
  out/tmp/cs/framework_cell.npz   lagged feature histograms for that cell
  out/tmp/cs/mix_k5.npz           the K=5 mixture the network emitted
  out/tmp/cs/cell_fares.npy       the fares that actually occurred
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
import config as C

PRED, BAR, INK, MUT = "#2e8b57", "#d2d2d2", "#222222", "#5a5a5a"
OWN, NBR, NET, PARM = "#2166ac", "#7fb3d5", "#4a4a4a", "#b8860b"
TW = 7.0
F = np.load(C.OUT/"tmp"/"cs"/"framework_cell.npz")
M = np.load(C.OUT/"tmp"/"cs"/"mix_k5.npz")
v = np.load(C.OUT/"tmp"/"cs"/"cell_fares.npy")

fig = plt.figure(figsize=(TW, 2.62))

def panel(x0, w, letter, title):
    ax = fig.add_axes([x0, .30, w, .52]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(x0, .955, letter, fontsize=8.0, fontweight="bold", color=INK, va="top")
    fig.text(x0 + .032, .955, title, fontsize=7.4, color=INK, va="top")
    return ax

def arrow(x):
    fig.patches.append(FancyArrow(x, .50, .030, 0, width=.004, head_width=.030,
                                  head_length=.012, length_includes_head=True,
                                  color="#999999", transform=fig.transFigure,
                                  figure=fig))

def minihist(ax, vals, x0, y0, w, h, color):
    vals = np.asarray(vals, float); m = vals.max() if vals.max() > 0 else 1.0
    bw = w/len(vals)
    for i, t in enumerate(vals):
        ax.add_patch(Rectangle((x0 + i*bw, y0), bw*.82, h*t/m,
                               facecolor=color, edgecolor="none"))
    ax.plot([x0, x0+w], [y0, y0], color="#cccccc", lw=.4)

# ------------------------------------------------- (a) features
a = panel(.022, .300, "(a)", "features, all before hour $t$")
for j, L in enumerate((4, 3, 2, 1)):
    x = .175 + j*.205
    minihist(a, F[f"ob_l{L}"], x, .56, .170, .24, OWN)
    minihist(a, F[f"nb_l{L}"], x, .22, .170, .24, NBR)
    a.text(x + .085, .10, f"$t-{L}$", ha="center", fontsize=5.8, color=MUT)
a.text(.155, .66, "zone $z$", ha="right", fontsize=6.0, color=OWN, fontweight="bold")
a.text(.155, .32, "neigh-\nbours", ha="right", fontsize=6.0, color=NBR,
       fontweight="bold", linespacing=1.1)
a.text(.5, -.06, "10-bin fare histograms at four lags,", ha="center",
       fontsize=5.8, color=MUT)
a.text(.5, -.20, "plus log counts, availability, hour, day type", ha="center",
       fontsize=5.8, color=MUT)
a.text(.5, -.37, "98 features", ha="center", fontsize=6.6, color=INK, fontweight="bold")
arrow(.332)

# ------------------------------------------------- (b) network
b = panel(.388, .165, "(b)", "network")
cols = [(.10, 7), (.37, 6), (.64, 5), (.91, 5)]
pts = []
for cx, n in cols:
    ys = np.linspace(.78, .30, n)
    pts.append([(cx, y) for y in ys])
for p, q in zip(pts, pts[1:]):
    for (x1, y1) in p:
        for (x2, y2) in q:
            b.plot([x1, x2], [y1, y2], color="#d8d8d8", lw=.22, zorder=1)
for col in pts:
    for (x, y) in col:
        b.add_patch(plt.Circle((x, y), .028, facecolor=NET, edgecolor="none", zorder=2))
for (cx, _), lab in zip(cols, ["98", "32", "16", "15"]):
    b.text(cx, .20, lab, ha="center", fontsize=6.0, color=INK, fontweight="bold")
b.text(.5, .07, "$\\tanh$, $\\tanh$, linear", ha="center", fontsize=5.8, color=MUT)
b.text(.5, -.20, "3,951 weights", ha="center", fontsize=6.6, color=INK, fontweight="bold")
arrow(.566)

# ------------------------------------------------- (c) mixture parameters
c = panel(.620, .120, "(c)", "mixture, $K{=}5$")
rows = [("$w$", M["pw"]/M["pw"].max()),
        ("$\\mu$", (M["pmu"]-M["pmu"].min())/np.ptp(M["pmu"])*.55+.45),
        ("$\\sigma$", M["psd"]/M["psd"].max())]
for r, (lab, vals) in enumerate(rows):
    y = .70 - r*.235
    c.text(-.02, y+.055, lab, ha="right", fontsize=6.6, color=INK)
    for i, t in enumerate(vals):
        c.add_patch(Rectangle((.10 + i*.175, y), .12, .14*t,
                              facecolor=PARM, edgecolor="none"))
    c.plot([.10, .975], [y, y], color="#cccccc", lw=.4)
c.text(.5, -.06, "weights, locations, spreads", ha="center", fontsize=5.8, color=MUT)
c.text(.5, -.37, "$3K=15$ numbers", ha="center", fontsize=6.6, color=INK, fontweight="bold")
arrow(.752)

# ------------------------------------------------- (d) density and loss
d = fig.add_axes([.800, .40, .185, .42])
XM = 130.0
d.hist(np.clip(v, 0, XM), bins=np.linspace(0, XM, 22), density=True, color=BAR,
       edgecolor="white", linewidth=.25, zorder=2)
xs = np.linspace(1, XM, 500)
z = (np.log(xs)[:, None]-M["pmu"][None, :])/M["psd"][None, :]
dens = ((M["pw"][None, :]*np.exp(-.5*z**2)/(M["psd"][None, :]*np.sqrt(2*np.pi))).sum(1))/xs
d.plot(xs, dens, color=PRED, lw=1.3, zorder=4)
d.set_xlim(0, XM); d.set_xticks([0, 100]); d.set_xticklabels(["\\$0", "\\$100"])
d.set_yticks([])
d.tick_params(colors=MUT, length=0, labelsize=5.8, pad=1)
for s in ("top", "right", "left"): d.spines[s].set_visible(False)
d.spines["bottom"].set_color("#cccccc")
fig.text(.800, .955, "(d)", fontsize=8.0, fontweight="bold", color=INK, va="top")
fig.text(.832, .955, "density, scored by NLL", fontsize=7.4, color=INK, va="top")
fig.text(.892, .25, "grey: fares in hour $t$", ha="center", fontsize=5.8, color=MUT)
fig.text(.892, .10, "NLL on 24 log-spaced bins", ha="center", fontsize=6.6,
         color=INK, fontweight="bold")

# PNG for quick viewing, PDF for the paper (vector, sharper in print),
# SVG for hand-editing in Inkscape / Illustrator / Figma. svg.fonttype
# "none" keeps plain labels as editable text; mathtext ($...$) still
# exports as outlines, so retype those as plain text if you need them.
for ext in ("png", "pdf", "svg"):
    if ext == "svg":
        matplotlib.rcParams["svg.fonttype"] = "none"
    out = C.OUT/"fig"/f"framework.{ext}"
    fig.savefig(out, dpi=400, facecolor="white")
    print("wrote", out)
