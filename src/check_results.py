"""Compare a fresh run in out/ against the reference numbers in results/.

Exits non-zero if any test NLL differs by more than TOL. Small differences
are expected: src/25_app_mdn.py stops on a wall-clock budget, so the fitted
model depends on machine speed (see the README).
"""
import sys, pathlib, csv
ROOT = pathlib.Path(__file__).resolve().parent.parent
TOL = 0.005

def load(path, key, val):
    with open(path) as f:
        return {tuple(r[k] for k in key): float(r[val]) for r in csv.DictReader(f)}

checks = [("app_mdn_results.csv", ("K", "model"), "test"),
          ("app_climatology_9m.csv", ("K",), "clim_test"),
          ("app_climatology_12m.csv", ("K",), "clim_test")]

worst, missing, bad = 0.0, [], 0
for name, key, val in checks:
    ref_p, new_p = ROOT/"results"/name, ROOT/"out"/name
    if not new_p.exists():
        missing.append(name); continue
    ref, new = load(ref_p, key, val), load(new_p, key, val)
    for k, v in ref.items():
        if k not in new:
            continue
        d = abs(new[k] - v)
        worst = max(worst, d)
        if d > TOL:
            bad += 1
            print(f"  DIFF {name} {k}: published {v:.4f}, this run {new[k]:.4f} ({d:+.4f})")

if missing:
    print("not rebuilt yet (run ./reproduce.sh): " + ", ".join(missing))
print(f"largest difference from the published numbers: {worst:.4f} (tolerance {TOL})")
sys.exit(1 if bad else 0)
