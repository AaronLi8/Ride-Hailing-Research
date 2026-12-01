"""Shared configuration: study window, paths, target registry, cleaning rules.

Everything downstream reads from here. Adding or changing a target is a
one-line edit to TARGETS -- no model code changes.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW    = ROOT / "data" / "raw"      # untouched monthly parquet from TLC
TRIPS  = ROOT / "data" / "trips"    # cleaned per-trip rows, one file per month
OUT    = ROOT / "out"               # tables and figures

# ---------------------------------------------------------------- study window
# Jul 2025 - Sep 2026. Entirely post-congestion-pricing (began Jan 5, 2025),
# so no discontinuity. 12 months train + 3 months test.
# Window: Jul 2025 - Sep 2026, 12 train + 3 test months.
# Entirely post-congestion-pricing (began Jan 5, 2025), so no discontinuity.
# The Flex Fare negative-fare artifact of Jul-Nov 2025 does NOT affect credit-card
# trips (0.00-0.04% negative in every month), so with the card-only population
# below, all 15 months are usable. See data_findings.md.
TRAIN_MONTHS = [f"2025-{m:02d}" for m in range(7, 13)] + \
               [f"2026-{m:02d}" for m in range(1, 7)]      # Jul 2025 - Jun 2026
TEST_MONTHS  = [f"2026-{m:02d}" for m in range(7, 10)]     # Jul - Sep 2026
ALL_MONTHS   = TRAIN_MONTHS + TEST_MONTHS                  # 15 months

# --------------------------------------------------------- study population
# PRIMARY POPULATION: METERED trips -- credit card (1) or cash (2). 75.30% of
# cleaned trips.
#
# The criterion is measurement validity, not payment instrument. On a metered
# trip, fare_amount IS what the driver earned. On a Flex Fare trip
# (payment_type 0, 20-30% of rows) fare_amount is the PASSENGER's upfront price
# set by the e-hail app; the driver is paid on a different schedule and the app
# takes a fee. Since this project forecasts DRIVER EARNINGS, Flex rows measure
# the wrong thing and are excluded.
#
# Also excluded: no-charge (3) and dispute (4), where the fare was not
# collected (<1.5% combined); unknown (5) and voided (6), negligible.
#
# The remaining selection is on HAIL TYPE -- street-hail metered vs
# app-dispatched upfront -- which is something a driver actually chooses, so it
# matches the decision being modeled. Payment instrument does not matter to a
# fare distribution; meter-vs-upfront does.
#
# NOTE: a card-only sub-filter (payment_type == 1) is required for any TIP
# target, because cash tips are never recorded. See TARGETS["tip"].
#
# Cleaned files on disk retain ALL payment types, so Flex and all-trip
# robustness analyses remain possible without rebuilding.
PRIMARY_POPULATION = "payment_type in (1, 2)"

SERVICE = "yellow"
URL_TMPL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{service}_tripdata_{month}.parquet"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

# ------------------------------------------------------- columns read from raw
READ_COLS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "PULocationID", "DOLocationID",
    "payment_type", "RatecodeID",
    "fare_amount", "tip_amount", "trip_distance",
]

# ------------------------------------------------------------- target registry
# Priority order per the plan: fare (1), distance (2), tip (3).
# `filter` is a pandas query string applied on top of the base cleaning.
# `transform` is how the model sees the value; "log" means fit on log(x).
# `hurdle` means a point mass must be modeled separately from the continuum.
TARGETS = {
    "fare": dict(
        priority=1, column="fare_amount", filter=None,
        transform="log", hurdle=False,
        note="Complete across all payment types. Primary target.",
    ),
    "distance": dict(
        priority=2, column="trip_distance", filter=None,
        transform="log", hurdle=False,
        note="Clean, no point mass. Free in the same rows. EV charging use case.",
    ),
    "tip": dict(
        priority=3, column="tip_amount", filter="payment_type == 1",
        transform="log", hurdle=True, deferred=True,
        note="DEFERRED -- not a target for the current scope. Needs its own "
             "card-only sub-filter (cash tips unrecorded). Mass at $0 + "
             "preset-ratio spikes, so it needs a hurdle model. "
             "Needs two-part model: P(tip=0) then distribution on positives.",
    ),
}

# ------------------------------------------------------------- time slots
# Chosen by held-out CRPS (src/choose_slots.py, src/slot_ablation.py).
#
# FINDING: for the historical-empirical baseline, slot definition does not
# matter. All seven schemes tested are within 1.42% on micro CRPS, and every
# paired 95% CI on macro CRPS straddles zero -- even 10 slots vs 120.
#
# The primary is therefore chosen on other grounds: it is the micro-best of
# those tested, an hour is the driver's decision horizon, adjacent hours
# genuinely differ (1.87x sampling noise, see data_findings.md), and the
# Tue-Thu collapse is earned (Tue vs Wed = 1.12x noise, i.e. indistinguishable).
#
# The deeper reason for fine slots: the empirical baseline cannot exploit
# resolution because it fragments its own sample. A pooled/learned model can.
# Fine slots are the resolution at which the model has room to win; coarsening
# would hide that before measuring it.
DAY_TYPES = {0: "Mon", 1: "Tue-Thu", 2: "Fri", 3: "Sat", 4: "Sun"}


def day_type(dow):
    """7 weekdays -> 5 day types. dow: 0=Mon .. 6=Sun."""
    import numpy as np
    return np.select([dow == 0, dow <= 3, dow == 4, dow == 5], [0, 1, 2, 3], default=4)


SLOT_PRIMARY = dict(hours=1, days="d5", n_slots=120)

# Ablations, one dimension moved at a time. A1/A3/A5 for the main table.
SLOT_ABLATIONS = [
    dict(id="A1", hours=1,  days="dow7", n_slots=168, tests="every weekday apart"),
    dict(id="A2", hours=1,  days="d2",   n_slots=48,  tests="weekday vs weekend only"),
    dict(id="A3", hours=1,  days="d1",   n_slots=24,  tests="no day split at all"),
    dict(id="A4", hours=2,  days="d5",   n_slots=60,  tests="mildly coarser time"),
    dict(id="A5", hours=4,  days="d5",   n_slots=30,  tests="much coarser time"),
    dict(id="A6", hours=12, days="d5",   n_slots=10,  tests="sanity floor"),
]

# -------------------------------------------------------- base cleaning bounds
# Conservative. Every rule logs how many rows it removed.
CLEAN = dict(
    fare_min=3.00,    fare_max=500.0,   # 3.00 = NYC yellow metered initial charge
    dist_min=0.01,    dist_max=100.0,
    tip_min=0.0,      tip_max=200.0,
    dur_min_s=60,     dur_max_s=6 * 3600,
    zone_min=1,       zone_max=263,     # 264/265 are "unknown", excluded
)

PAYMENT_CARD = 1      # payment_type code for credit card
RATECODE_JFK = 2      # JFK flat fare -- source of the airport point mass
