"""The price model sees only data from before the auction, and copes with gaps."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadforecast.backtest import issue_time_for, load_smard_15min
from loadforecast.features.availability import RULES, classify_column
from loadforecast.features.build import AFTER_AUCTION_FEATURES, DE_PRICE, WEATHER, price_features
from loadforecast.models.predict import DEFAULT_XGB_PRICE_DIR, xgboost_price_predict_full

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "smard_merged_15min.parquet"
MODEL = ROOT / DEFAULT_XGB_PRICE_DIR
LATE = ["fc_gen__photovoltaics_and_wind", "fc_cons__residual_load"]  # at SMARD at about 18:00
pytestmark = pytest.mark.skipif(not PARQUET.exists(), reason="parquet not present")

DAYS = [date(2024, 12, 25), date(2025, 10, 26), date(2025, 10, 27), date(2026, 3, 29), date(2026, 3, 30)]


def _window(day: date) -> pd.DataFrame:
    issue = issue_time_for(day)
    return load_smard_15min(PARQUET).loc[issue - pd.Timedelta(days=20): issue + pd.Timedelta(days=3)]


@pytest.mark.parametrize("day", DAYS)
def test_values_from_after_the_auction_change_nothing(day):
    issue, df = issue_time_for(day), _window(day)
    corrupt = df.copy()
    for col in corrupt.columns:
        corrupt.loc[corrupt.index >= issue + RULES[classify_column(col)].max_age_offset, col] = 1e9
    delivery = pd.Timestamp(day, tz="Europe/Berlin")
    corrupt.loc[delivery:, LATE] = 1e9
    pd.testing.assert_frame_equal(price_features(corrupt, issue), price_features(df, issue))


def test_day_before_price_is_yesterdays_price():
    day = date(2026, 4, 15)
    features = price_features(_window(day), issue_time_for(day))
    expected = _window(day)[DE_PRICE].loc[features.index - pd.Timedelta(days=1)]
    np.testing.assert_array_equal(features["de_price__lag_96qh"], expected)


def test_missing_day_before_price_uses_two_days_before():
    day, df = date(2026, 4, 15), _window(date(2026, 4, 15))
    df.loc[pd.Timestamp("2026-04-14 18:00", tz="Europe/Berlin"):, DE_PRICE] = np.nan
    lag = price_features(df, issue_time_for(day))
    np.testing.assert_array_equal(lag["de_price__lag_96qh"].iloc[72:], lag["de_price__lag_192qh"].iloc[72:])
    assert (lag["de_price__lag_96qh"].iloc[:72] != lag["de_price__lag_192qh"].iloc[:72]).any()


def test_columns_are_those_of_the_stored_model():
    """XGBoost reads the columns by position."""
    day = date(2026, 4, 15)
    columns = list(price_features(_window(day), issue_time_for(day)).columns)
    assert columns == json.loads((MODEL / "meta.json").read_text())["feature_cols"]
    assert not set(columns) & set(AFTER_AUCTION_FEATURES)


@pytest.mark.parametrize(("missing", "has_forecast"), [(48, True), (49, False)])
@pytest.mark.parametrize("column", WEATHER)
def test_no_forecast_when_most_of_a_weather_input_is_missing(column, missing, has_forecast):
    day, df = date(2026, 4, 15), _window(date(2026, 4, 15))
    start = pd.Timestamp(day, tz="Europe/Berlin")
    df.loc[start: start + pd.Timedelta(minutes=15 * (missing - 1)), column] = np.nan
    forecast = xgboost_price_predict_full(df, issue_time_for(day), model_dir=MODEL)
    assert forecast.shape == (96, 3)
    assert forecast.notna().all(axis=None) == has_forecast
    assert forecast.isna().all(axis=None) != has_forecast
