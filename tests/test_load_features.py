"""The load model sees only data from before the auction, and copes with late and false values."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadforecast.backtest import issue_time_for, load_smard_15min
from loadforecast.features.availability import RULES, classify_column
from loadforecast.features.build import (
    ACTUAL_LOAD,
    ACTUAL_RESIDUAL,
    AFTER_AUCTION_FEATURES,
    TSO_LOAD_FC,
    WEATHER,
    load_features,
)
from loadforecast.models.predict import DEFAULT_XGB_LOAD_DIR, xgboost_load_predict_full

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "smard_merged_15min.parquet"
MODEL = ROOT / DEFAULT_XGB_LOAD_DIR
LATE = ["fc_gen__photovoltaics_and_wind", "fc_cons__residual_load"]  # at SMARD at about 18:00
pytestmark = pytest.mark.skipif(not PARQUET.exists(), reason="parquet not present")

sys.path.insert(0, str(ROOT / "scripts"))  # the load script imports the price script
spec = importlib.util.spec_from_file_location("_train_load", ROOT / "scripts" / "train_xgboost_load.py")
tl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tl)

DAY = date(2026, 4, 15)
ISSUE = issue_time_for(DAY)
QH = pd.Timedelta(minutes=15)


def _window(day: date) -> pd.DataFrame:
    issue = issue_time_for(day)
    return load_smard_15min(PARQUET).loc[issue - pd.Timedelta(days=20): issue + pd.Timedelta(days=3)]


@pytest.fixture
def df():
    return _window(DAY)


@pytest.mark.parametrize("day", [date(2024, 12, 25), date(2025, 10, 27), date(2026, 3, 29), date(2026, 3, 30), DAY])
def test_values_from_after_the_auction_change_nothing(day):
    issue, df = issue_time_for(day), _window(day)
    corrupt = df.copy()
    for col in corrupt.columns:
        corrupt.loc[corrupt.index >= issue + RULES[classify_column(col)].max_age_offset, col] = 1e4
    corrupt.loc[pd.Timestamp(day, tz="Europe/Berlin"):, LATE] = 1e4
    pd.testing.assert_frame_equal(load_features(corrupt, issue), load_features(df, issue))


def test_operator_errors_use_the_newest_known_load(df):
    """The load stops 26 hours before the cut-off. Its last 24 hours have an error of 150, all others of 100."""
    end = ISSUE - pd.Timedelta(hours=26)
    df[ACTUAL_LOAD] = df[TSO_LOAD_FC] + 100.0
    df.loc[end - pd.Timedelta(hours=24): end - QH, ACTUAL_LOAD] += 50
    df.loc[end:, ACTUAL_LOAD] = np.nan
    features = load_features(df, ISSUE)
    assert features["tso_err_last_24h"].to_numpy() == pytest.approx(150)
    # D-2 is known until 09:45. Later quarter hours fall back to D-3.
    assert features["tso_residual_err__lag_96qh"].to_numpy() == pytest.approx(150)


def test_yesterdays_error_is_used_until_the_cut_off(df):
    error = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    df[ACTUAL_LOAD], df[TSO_LOAD_FC] = 1000 + error, 1000.0
    features = load_features(df, ISSUE)
    lag = features["tso_residual_err__lag_96qh"].to_numpy()
    start = error[features.index[0]]
    assert lag[:48] == pytest.approx(start + np.arange(48) - 96)  # 00:00 to 11:45 of D-1
    assert lag[48:] == pytest.approx(start + np.arange(48, 96) - 192)  # 12:00 to 23:45 of D-2
    assert features["tso_err_week_same_time"].iloc[0] == pytest.approx(start - 96 * 5)  # mean of D-2 to D-8
    newest = error[ISSUE - QH]
    assert features["tso_err_last_24h"].iloc[0] == pytest.approx(newest - 95 / 2)
    assert features["tso_err_last_7d"].iloc[0] == pytest.approx(newest - (7 * 96 - 1) / 2)


@pytest.mark.parametrize("column", [ACTUAL_LOAD, ACTUAL_RESIDUAL])
def test_impossible_load_counts_as_missing(df, column):
    at = ISSUE - pd.Timedelta(hours=20)
    faulty, missing = df.copy(), df.copy()
    faulty.loc[at, column], missing.loc[at, column] = 1_078_926, np.nan
    pd.testing.assert_frame_equal(load_features(faulty, ISSUE), load_features(missing, ISSUE))
    assert faulty.loc[at, column] == 1_078_926  # the caller's data stay as they are


def test_columns_are_those_of_the_stored_model(df):
    """XGBoost reads the columns by position."""
    columns = list(load_features(df, ISSUE).columns)
    assert columns == json.loads((MODEL / "meta.json").read_text())["feature_cols"]
    assert not set(columns) & set(AFTER_AUCTION_FEATURES)


def test_forecast_without_weather(df):
    df.loc[pd.Timestamp(DAY, tz="Europe/Berlin"):, list(WEATHER)] = np.nan
    forecast = xgboost_load_predict_full(df, ISSUE, model_dir=MODEL)
    assert forecast.shape == (96, 3)
    assert forecast.notna().all(axis=None)


def test_no_forecast_without_the_operators_forecast(df):
    df.loc[pd.Timestamp(DAY, tz="Europe/Berlin"):, TSO_LOAD_FC] = np.nan
    assert xgboost_load_predict_full(df, ISSUE, model_dir=MODEL).isna().all(axis=None)


def test_band_is_wider_than_the_raw_quantiles(df, tmp_path):
    for file in MODEL.glob("xgb_*.json"):
        (tmp_path / file.name).write_bytes(file.read_bytes())
    raw = xgboost_load_predict_full(df, ISSUE, model_dir=tmp_path)
    band = xgboost_load_predict_full(df, ISSUE, model_dir=MODEL)
    q_hat = json.loads((MODEL / "conformal.json").read_text())["q_hat"]
    assert q_hat > 0
    pd.testing.assert_frame_equal(band - raw, pd.DataFrame({"p10": -q_hat, "p50": 0.0, "p90": q_hat}, index=raw.index),
                                  atol=1e-2)


def test_training_leaves_out_a_day_with_an_impossible_target(df):
    days = [date(2026, 4, 13), date(2026, 4, 14)]
    df.loc[pd.Timestamp("2026-04-14 18:30", tz="Europe/Berlin"), ACTUAL_LOAD] = 1_078_926
    X, y, cols = tl.build_dataset(df, days)
    assert X.shape == (96, len(cols))
    assert np.abs(y).max() < 30_000


def test_recent_error_rule_finds_a_linear_correction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    X[0, 0] = np.nan
    y = 0.5 * np.nan_to_num(X[:, 0]) + 0.25 * X[:, 1] + 3
    assert tl.recent_error_mae(X, y, X[1:], y[1:], tl.RECENT_ERRORS) == pytest.approx(0, abs=1e-9)
