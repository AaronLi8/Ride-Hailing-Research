"""Export the two Figure 1 cells to out/fig1_cells.csv.

Only needed on a machine with no parquet engine (no pyarrow / fastparquet),
where plot_app_motivation.py falls back to that CSV. On a normal machine the
plot script reads out/apptrips/*.parquet directly and this script is unused.

Reads the parquet files with minipq.py, a minimal pure-Python reader in this
directory. Validated against pyarrow-derived figures: Lower East Side
2026-05-17 00h n=150 mean $31.52 2.7% over $50; Midtown Center 2025-12-08 20h
n=184 mean $31.79 17.4% over $50.
"""
import sys, pathlib, datetime, statistics, csv
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import minipq, config as C

EPOCH = datetime.date(1970, 1, 1)
PAIR = [(148, "2026-05-17", 0), (161, "2025-12-08", 20)]

rows = []
for z, d, h in PAIR:
    p = C.OUT / "apptrips" / f"{d[:7]}.parquet"
    md = minipq.footer(p)
    col = {k: minipq.read_all(p, md, k)
           for k in ("zone", "date", "hour", "fare_amount")}
    tgt = (datetime.date(*map(int, d.split("-"))) - EPOCH).days
    v = [f for zz, dd, hh, f in zip(col["zone"], col["date"], col["hour"],
                                    col["fare_amount"])
         if zz == z and dd == tgt and hh == h]
    print(f"zone {z} {d} {h:02d}h  n={len(v)}  mean=${sum(v)/len(v):.4f}  "
          f"median=${statistics.median(v):.2f}  "
          f">\\$50={100*sum(1 for x in v if x > 50)/len(v):.2f}%")
    rows += [(z, d, h, f) for f in v]

out = C.OUT / "fig1_cells.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["zone", "date", "hour", "fare_amount"]); w.writerows(rows)
print("wrote", out, len(rows), "rows")
