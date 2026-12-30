"""Train the production load model (XGBoost, P10/P50/P90) on the newest data.

  - Target: actual load minus the operator's forecast, in MWh per quarter hour.
  - Inputs: `load_features`, only data that is public before the auction.

Periods, model settings and the rule for replacing the stored model are those of
`train_xgboost_price.py`. The model must also beat two simple forecasts on the
check weeks: the operator's own, and the operator's corrected by its recent errors.

Run it by hand:  python scripts/train_xgboost_load.py
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from train_xgboost_price import (
    CHECK_DAYS,
    CONTEXT,
    FIRST_DAY,
    PARQUET,
    QUANTILES,
    STOP_DAYS,
    _drange,
    predict,
    train,
    update_model,
)

from loadforecast.backtest import issue_time_for, load_smard_15min
from loadforecast.features.build import load_features, target_residual, without_faulty_load

OUT_DIR = Path("model_checkpoints/xgboost_load_v2")
ACTUAL_LOAD = "actual_cons__grid_load"
RECENT_ERRORS = ["tso_err_last_24h", "tso_err_last_7d"]


def build_dataset(df: pd.DataFrame, dates: list[date]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (X, y, feature_cols) with 96 rows per day. Days without a full target are left out."""
    X_list, y_list, cols = [], [], []
    for d in dates:
        issue = issue_time_for(d)
        window = df.loc[issue - CONTEXT: issue + pd.Timedelta(days=2)]
        target = target_residual(without_faulty_load(window), issue)
        if target.isna().any():
            continue
        features = load_features(window, issue)
        cols = features.columns.tolist()
        X_list.append(features.to_numpy(dtype=np.float32))
        y_list.append(target.to_numpy(dtype=np.float32))
    return np.vstack(X_list), np.concatenate(y_list), cols


def recent_error_mae(X, y, X_check, y_check, cols: list[str]) -> float:
    """Error of the operator's forecast plus a linear correction from its recent errors."""
    def design(x):
        return np.column_stack([x[:, [cols.index(c) for c in RECENT_ERRORS]], np.ones(len(x))])

    known = ~np.isnan(design(X)).any(axis=1)
    weights, *_ = np.linalg.lstsq(design(X)[known], y[known], rcond=None)
    return float(np.abs(np.nan_to_num(design(X_check)) @ weights - y_check).mean())


def main() -> None:
    df = load_smard_15min(PARQUET)
    last = df[ACTUAL_LOAD].last_valid_index().tz_convert("Europe/Berlin").date()
    check = last - timedelta(days=CHECK_DAYS - 1)
    stop = check - timedelta(days=STOP_DAYS)

    X, y, cols = build_dataset(df, _drange(FIRST_DAY, stop - timedelta(days=1)))
    X_stop, y_stop, _ = build_dataset(df, _drange(stop, check - timedelta(days=1)))
    X_check, y_check, _ = build_dataset(df, _drange(check, last))
    print(f"Train {FIRST_DAY} to {stop - timedelta(days=1)}, stop {stop}, check {check} to {last}")

    models = train(X, y, np.ones(len(y)), X_stop, y_stop)
    operator = float(np.abs(y_check).mean())
    corrected = recent_error_mae(X, y, X_check, y_check, cols)
    print(f"Error on the {len(y_check) // 96} check days, MWh per quarter hour:")
    print(f"  operator:                 {operator:6.1f}")
    print(f"  operator + recent errors: {corrected:6.1f}")
    error = float(np.abs(predict(models, X_check)[:, 1] - y_check).mean())
    if error >= min(operator, corrected):
        raise SystemExit(f"The new model has {error:.1f}. It does not beat the simple forecasts, so nothing is stored.")

    stored = update_model(models, {
        "model": "xgboost_load_v2",
        "target": "actual load minus the operator's forecast (MWh per quarter hour)",
        "quantiles": list(QUANTILES),
        "feature_cols": cols,
        "train_window": [str(FIRST_DAY), str(stop - timedelta(days=1))],
        "stop_window": [str(stop), str(check - timedelta(days=1))],
        "check_window": [str(check), str(last)],
        "best_iterations": [models[q].best_iteration for q in QUANTILES],
    }, X_check, y_check, OUT_DIR, unit="MWh per quarter hour")
    print(f"Stored the new model in {OUT_DIR}" if stored else "Kept the stored model")


if __name__ == "__main__":
    main()
