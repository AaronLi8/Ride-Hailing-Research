# Predicting the Distribution, Not the Average

Code and derived data for *Predicting the Distribution, Not the Average:
Per-Trip Fare Forecasting for Dynamically Priced Ride-Hailing* (ACM TRUST
2027 Education Symposium, High School Students track).

We predict the whole **distribution** of the next hour's per-trip fare for a
New York City taxi zone with a mixture density network, rather than its
mean. Everything in the paper can be rebuilt from public data with the
scripts here.

## What the data is

This is **not** Uber/Lyft high-volume for-hire (HVFHV) data. It is NYC
**yellow-taxi "Flex Fare"** trips: yellow cabs hailed through an app and
quoted a price up front instead of running the meter. Uber and Lyft appear
as the *dispatching* apps — TLC records them in `request_source` as HV0003
and HV0005 — but the vehicle is a yellow taxi and the record is a
yellow-taxi record.

`fare_amount` on these trips is the **price charged to the passenger**, not
the amount paid to the driver; TLC's upfront-pricing rules permit the two to
differ. Nothing here estimates driver earnings.

The platform field exists in only 4 of the 15 months, so app-dispatched
trips are selected by `payment_type == 0`. On the months where both are
available that rule has 100% recall and 93.8% precision.

## Study set

| | |
|---|---|
| Window | July 2025 – September 2026 (15 months) |
| Cleaned app-dispatched trips | 12,559,548 across 259 zones |
| Target cells (zone x date x hour, >= 50 trips) | 31,923 in 68 zones |
| Split (chronological, never random) | train Jul 2025–Mar 2026 · val Apr–Jun 2026 · test Jul–Sep 2026 |

## Reproducing

Python 3.10+. `pip install -r requirements.txt`.

```bash
python src/00_download.py              # fetch TLC monthly files into data/raw/
python src/studies/geo_neighbors.py    # zone adjacency -> out/geo_neighbors.parquet
python src/22_build_app_trips.py       # select + clean app-dispatched trips
python src/23_app_cells.py             # aggregate to (zone, date, hour)
python src/24_app_features.py          # 98 features + the 24-bin target grid
python src/25_app_mdn.py               # K sweep, linear and 32-16 DNN
python src/26_app_climatology.py       # pooled-slot baseline (HIST=9 or 12)
```

Then the analyses and figures:

```bash
python src/studies/app_win_cells.py    # per-cell scores for K=5
python src/studies/app_when_wins.py    # where the advantage concentrates
python src/studies/app_significance.py # zone-clustered bootstrap
python src/figures/plot_app_motivation.py   # Figure 1
python src/figures/plot_zone_maps.py        # Figure 2  (needs the zone shapefile, below)
python src/figures/plot_app_wins.py         # Figure 4
python src/figures/plot_storm_cell.py       # Figure 5
```

`src/00_download.py` is idempotent and skips files already present. If the
network is unavailable it writes `data/raw/URLS.txt` and exits non-zero so
the files can be fetched another way.

Figure 2 additionally needs TLC's zone shapefile, which is not published
with the trip records:

```bash
mkdir -p data/raw/taxi_zones && cd data/raw/taxi_zones
curl -O https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip && unzip taxi_zones.zip
```

### A note on run time and determinism

`src/25_app_mdn.py` stops training on a **wall-clock budget**, so the fitted
model depends on how fast the machine is. That acts as undeclared early
stopping: training to convergence makes validation NLL *worse*. If you want
a reproducible fit, replace the time check with early stopping on the
validation split. The published numbers correspond to the early-stopped fit.

## What is included, and what is not

The pipeline reads and writes `out/`, which is gitignored. `results/` holds
reference copies of the small artifacts the paper's numbers come from, so a
reader can check any figure in the paper without running anything, and so a
rerun can be compared against them:

```bash
./reproduce.sh                  # the whole pipeline, in order
python src/check_results.py     # compare out/ against results/
```

Included: all pipeline code, the reference artifacts (`results/`) and the
figures (`figures/`).

`results/app_cells.parquet` (39 MB) is the **processed dataset**: every
(zone, date, hour) cell over the 15 months, with its trip count and the mean
and spread of its log fares. With it you can rerun everything from the
feature build onward without downloading the 956 MB of raw TLC files.

Not included, because they exceed GitHub's 100 MB per-file limit or are
cheaply regenerable: the raw TLC monthly files (~956 MB), `out/apptrips/`
(~160 MB, one step from the raw files) and `app_features.parquet` (150 MB,
one step from `app_cells.parquet`). `./reproduce.sh` recreates all three.

`results/` holds:

| file | what it is |
|---|---|
| `app_mdn_results.csv` | test and validation NLL for every K, linear and DNN |
| `app_climatology_9m.csv`, `app_climatology_12m.csv` | baseline NLL by K |
| `app_k5_percell.parquet` | per-cell predicted and climatology scores at K=5 |
| `app_cells.parquet` | the processed dataset: every cell-hour, 15 months |
| `geo_neighbors.parquet` | the six nearest zones for each zone |
| `app_target_edges.npy` | the 24 log-spaced bin edges, $3.00–$100.12 |

## Headline result

Test NLL in nats per trip, lower is better; test quarter held out entirely.

| K | clim. 9mo | clim. 12mo | linear | DNN 32–16 |
|---|---|---|---|---|
| 1 | 2.6116 | 2.6040 | 2.5746 | 2.5875 |
| 3 | 2.6140 | **2.6032** | 2.5719 | 2.5772 |
| 5 | 2.6159 | 2.6044 | **2.5705** | **2.5702** |
| 7 | 2.6174 | 2.6055 | 2.5724 | 2.5716 |
| 9 | 2.6184 | 2.6063 | 2.5735 | 2.5703 |

Every predictor setting beats every baseline setting. The model used in the
paper is the DNN at K=5, selected on the validation quarter.

## Data source and licence

Trip records and the zone shapefile are published by the New York City Taxi
and Limousine Commission: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>.
Code in this repository is released under the MIT Licence (`LICENSE`).

## Citing

> A. Li, Y. Li and X. Kong. Predicting the Distribution, Not the Average:
> Per-Trip Fare Forecasting for Dynamically Priced Ride-Hailing. ACM TRUST
> 2027 Education Symposium, High School Students track (Submitted).

Repository: <https://github.com/AaronLi8/Ride-Hailing-Research>
