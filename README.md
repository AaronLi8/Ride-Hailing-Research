# Predicting the Distribution, Not the Average

Code and derived data for *Predicting the Distribution, Not the Average:
Per-Trip Fare Forecasting for Dynamically Priced Ride-Hailing* (ACM TRUST
2027 Education Symposium, High School Students track).

We predict the whole **distribution** of the next hour's per-trip fare for a
New York City taxi zone with a mixture density network, rather than its mean.

## What the data is

NYC yellow-taxi **"Flex Fare"** records: yellow cabs hailed through an app and
quoted a price up front instead of running the meter. This is **not** the
high-volume for-hire (HVFHV) dataset — Uber and Lyft appear only as the
dispatching apps. `fare_amount` is the **price charged to the passenger**, not
the amount paid to the driver; nothing here estimates driver earnings.

Fifteen months, July 2025 – September 2026. After cleaning: 12,559,548 trips
across 259 zones. Splits are chronological, never random — train Jul 2025–Mar
2026, validation Apr–Jun 2026, test Jul–Sep 2026.

## Results

Test NLL in nats per trip, lower is better; test quarter held out entirely.

| K | clim. 9mo | clim. 12mo | linear | DNN 32–16 |
|---|---|---|---|---|
| 1 | 2.6116 | 2.6040 | 2.5746 | 2.5875 |
| 3 | 2.6140 | 2.6032 | 2.5719 | 2.5772 |
| 5 | 2.6159 | 2.6044 | 2.5705 | **2.5702** |
| 7 | 2.6174 | 2.6055 | 2.5724 | 2.5716 |
| 9 | 2.6184 | 2.6063 | 2.5735 | 2.5703 |

The paper uses the DNN at K=5, selected on the validation quarter. These
numbers come from `results/app_mdn_results.csv` and
`results/app_climatology_{9m,12m}.csv`.

## Reproducing

Python 3.10+, then:

```sh
pip install -r requirements.txt
./reproduce.sh                   # download, clean, build features, fit, score
python src/check_results.py      # compare out/ against results/
```

`src/00_download.py` fetches about 956 MB of public TLC files into
`data/raw/`, and every stage writes to `out/`. Neither directory is in the
repository; the scripts create them. Figure 2 additionally needs TLC's zone
shapefile — see `src/figures/plot_zone_maps.py`.

One caveat worth knowing: `src/25_app_mdn.py` stops training on a wall-clock
budget, so the fit depends on machine speed. The published numbers correspond
to that early-stopped fit; for a reproducible one, replace the time check with
early stopping on the validation split.

## Layout

```
src/       the pipeline (00, 22–26), plus studies/ and figures/
results/   the published numbers, to check a rerun against
figures/   the figures as they appear in the paper
```

## Source and licence

Trip records and the zone shapefile are published by the New York City Taxi
and Limousine Commission:
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>.
Code in this repository is released under the MIT Licence (`LICENSE`).

## Citing

> A. Li, Y. Li and X. Kong. Predicting the Distribution, Not the Average:
> Per-Trip Fare Forecasting for Dynamically Priced Ride-Hailing. ACM TRUST
> 2027 Education Symposium, High School Students track (Submitted).
