"""Freshness check: do the committed data give a forecast for the day that matters?

The daily GitHub Action runs this last, after the commit, so a red run means
that the dashboard shows old or incomplete data. It never blocks new data.

Before 11:00 Berlin the check wants a forecast for today, after that for
tomorrow. GitHub can start the run many hours late, also after midnight, when
the TSO has not published tomorrow's load forecast yet.

Exits 1 if a model gives NaN for that day, or if the newest actual load is
older than MAX_AGE.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from loadforecast.backtest import issue_time_for, load_smard_15min
from loadforecast.models.predict import (
    xgboost_load_predict_full,
    xgboost_price_predict_full,
)

PARQUET = "smard_merged_15min.parquet"
ACTUAL_LOAD = "actual_cons__grid_load"
MAX_AGE = pd.Timedelta(hours=48)  # 35 h was the oldest in 60 daily commits, Oct-Dec 2026
TSO_PUBLISHED_HOUR = 11  # Berlin


def target_day(now: pd.Timestamp) -> date:
    """The delivery day that must have a forecast at `now`."""
    berlin = now.tz_convert("Europe/Berlin")
    return berlin.date() + timedelta(days=int(berlin.hour >= TSO_PUBLISHED_HOUR))


def stale_load(actual: pd.Series, now: pd.Timestamp) -> str | None:
    """A failure text if the newest non-empty value is older than MAX_AGE."""
    newest = actual.last_valid_index()
    if newest is None:
        return "data: no actual load at all"
    age = now - newest
    if age > MAX_AGE:
        return f"data: newest actual load is {age / pd.Timedelta(hours=1):.0f} h old"
    return None


def main() -> int:
    now = pd.Timestamp.now(tz="UTC")
    df = load_smard_15min(PARQUET)
    day = target_day(now)
    issue = issue_time_for(day)
    print(f"Freshness: delivery {day}, issue {issue}, parquet max {df.index.max()}")

    failures: list[str] = []
    stale = stale_load(df[ACTUAL_LOAD], now)
    if stale:
        failures.append(stale)

    # --- Load model -----------------------------------------------------
    try:
        load_fc = xgboost_load_predict_full(df, issue)
        n_nan = int(load_fc["p50"].isna().sum())
        if n_nan > 0:
            failures.append(f"load: P50 has {n_nan}/96 NaN")
        else:
            print(f"  load:  P50 range {load_fc['p50'].min():.0f} -> "
                  f"{load_fc['p50'].max():.0f} MW   OK")
    except Exception as e:  # noqa: BLE001
        failures.append(f"load: {type(e).__name__}: {e}")

    # --- Price model ----------------------------------------------------
    try:
        price_fc = xgboost_price_predict_full(df, issue)
        n_nan = int(price_fc["p50"].isna().sum())
        if n_nan > 0:
            failures.append(f"price: P50 has {n_nan}/96 NaN")
        else:
            print(f"  price: P50 range {price_fc['p50'].min():.1f} -> "
                  f"{price_fc['p50'].max():.1f} EUR/MWh   OK")
    except Exception as e:  # noqa: BLE001
        failures.append(f"price: {type(e).__name__}: {e}")

    if failures:
        for f in failures:
            print(f"::error::Forecast for {day}: {f}")
        return 1
    print("\nFreshness OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
