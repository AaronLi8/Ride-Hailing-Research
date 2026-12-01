#!/bin/sh
# Rebuild every number in the paper from the public TLC files.
# Stop at the first failure; each step is idempotent and skips completed work.
set -e

echo "== 1/7  download TLC monthly files"      ; python3 src/00_download.py
echo "== 2/7  zone adjacency"                  ; python3 src/studies/geo_neighbors.py
echo "== 3/7  select and clean app-dispatched trips"; python3 src/22_build_app_trips.py
echo "== 4/7  aggregate to (zone, date, hour)" ; python3 src/23_app_cells.py
echo "== 5/7  98 features and the 24-bin grid" ; python3 src/24_app_features.py
echo "== 6/7  K sweep: linear and DNN 32-16"   ; python3 src/25_app_mdn.py
echo "== 7/7  climatology baseline"
HIST=9  python3 src/26_app_climatology.py
HIST=12 python3 src/26_app_climatology.py

echo
echo "done. compare against the published numbers with:"
echo "    python3 src/check_results.py"
