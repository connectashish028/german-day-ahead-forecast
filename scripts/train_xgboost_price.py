"""Train the production price model (XGBoost, P10/P50/P90) on the newest data.

Dates move with the data. The last 4 weeks with prices are the check weeks, the
4 weeks before stop the training early, and everything older trains the model:

  - Target: day-ahead price in EUR/MWh.
  - Inputs: `price_features`, only data that is public before the auction.
  - Sample weights: 3x holidays + Sundays, 0.5x 2022-2023.

The new model replaces the stored one only if its error on the check weeks is
lower. The band is fitted again on the check weeks in both cases. The script also
prints the error of a linear model and of "same price as the day before".

Run it by hand:  python scripts/train_xgboost_price.py
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import holidays as hols
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from loadforecast import conformal
from loadforecast.backtest import issue_time_for, load_smard_15min
from loadforecast.features.build import price_features

PARQUET = "smard_merged_15min.parquet"
OUT_DIR = Path("model_checkpoints/xgboost_price_v2")
PRICE_COL = "price__germany_luxembourg"
QUANTILES = (0.10, 0.50, 0.90)
FIRST_DAY = date(2022, 1, 15)  # the longest lag is 14 days
CHECK_DAYS = 28
STOP_DAYS = 28
CONTEXT = pd.Timedelta(days=20)  # longest look-back of `price_features` is 14 days

WEIGHT_OLD_YEARS = 0.5
WEIGHT_HOLIDAY_OR_SUN = 3.0


def _drange(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def _sample_weight(delivery_date: date, federal_holidays: set) -> float:
    w = 1.0
    if delivery_date.year in (2022, 2023):
        w *= WEIGHT_OLD_YEARS
    if delivery_date.weekday() == 6 or delivery_date in federal_holidays:
        w *= WEIGHT_HOLIDAY_OR_SUN
    return w


def build_dataset(df: pd.DataFrame, dates: list[date]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stack one (96, n_features) feature matrix per issue time. Returns
    (X, y, sample_weights, feature_cols). Target is raw price."""
    federal_holidays = hols.country_holidays("DE", years=range(2022, dates[-1].year + 1))
    X_list, y_list, w_list, feature_cols = [], [], [], None
    for d in dates:
        issue = issue_time_for(d)
        features = price_features(df.loc[issue - CONTEXT: issue + pd.Timedelta(days=2)], issue)
        target = df[PRICE_COL].reindex(features.index).to_numpy()
        if np.isnan(target).any():
            continue
        if feature_cols is None:
            feature_cols = features.columns.tolist()
        X_list.append(features.to_numpy(dtype=np.float32))
        y_list.append(target.astype(np.float32))
        w = _sample_weight(d, federal_holidays)
        w_list.append(np.full(96, w, dtype=np.float32))
    if not X_list:
        raise RuntimeError("No usable training samples — check date range.")
    return (
        np.vstack(X_list),
        np.concatenate(y_list),
        np.concatenate(w_list),
        feature_cols,
    )


def train(X, y, w, X_stop, y_stop) -> dict:
    models = {}
    for q in QUANTILES:
        models[q] = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            learning_rate=0.05,
            max_depth=6,
            n_estimators=800,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=42,
        )
        models[q].fit(X, y, sample_weight=w, eval_set=[(X_stop, y_stop)], verbose=False)
    return models


def predict(models: dict, X) -> np.ndarray:
    """P10, P50 and P90, sorted per row as in production."""
    return np.sort(np.stack([models[q].predict(X) for q in QUANTILES], axis=1), axis=1)


def linear_mae(X, y, X_check, y_check) -> float:
    """Error of one ridge model per hour of the day, trained on the last two years."""
    X, y = X[-728 * 96:], y[-728 * 96:]
    median = np.nanmedian(X, axis=0)
    X, X_check = np.where(np.isnan(X), median, X), np.where(np.isnan(X_check), median, X_check)
    errors = []
    for hour in range(24):
        fit = np.arange(len(X)) % 96 // 4 == hour
        check = np.arange(len(X_check)) % 96 // 4 == hour
        scaler = StandardScaler().fit(X[fit])
        # An input far outside its past range gives a linear model absurd prices.
        model = Ridge(100).fit(scaler.transform(X[fit]).clip(-3, 3), y[fit])
        errors.append(np.abs(model.predict(scaler.transform(X_check[check]).clip(-3, 3)) - y_check[check]))
    return float(np.concatenate(errors).mean())


def fit_band(y, p10, p90) -> dict:
    """The band correction for conformal.json. It never makes the band narrower."""
    cal = conformal.fit(y, p10, p90)
    return {**asdict(cal), "q_hat": max(cal.q_hat, 0.0)}


def load_stored(out_dir: Path) -> dict | None:
    if not (out_dir / "meta.json").exists():
        return None
    models = {q: xgb.XGBRegressor() for q in QUANTILES}
    for q, model in models.items():
        model.load_model(out_dir / f"xgb_q{int(q * 100):02d}.json")
    return models


def update_model(models: dict, meta: dict, X_check, y_check, out_dir: Path, unit: str = "EUR/MWh") -> bool:
    """Store `models` if they beat the stored ones on the check weeks, and fit the band
    of the model that stays. Returns True if the new model was stored."""
    def mae(pred):
        return float(np.abs(pred[:, 1] - y_check).mean())

    pred = predict(models, X_check)
    stored = load_stored(out_dir)
    stored_pred = predict(stored, X_check) if stored else None
    better = stored is None or mae(pred) < mae(stored_pred)
    print(f"  new model:                {mae(pred):6.2f}")
    if stored:
        print(f"  stored model:             {mae(stored_pred):6.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if better:
        for q, model in models.items():
            model.save_model(out_dir / f"xgb_q{int(q * 100):02d}.json")
        (out_dir / "meta.json").write_text(json.dumps({**meta, "check_mae": mae(pred), "unit": unit}, indent=2))
    else:
        pred = stored_pred
    band = {**fit_band(y_check, pred[:, 0], pred[:, 2]), "cal_window": meta["check_window"]}
    (out_dir / "conformal.json").write_text(json.dumps(band, indent=2))
    print(f"Band: {band['cal_coverage_pre']:.0%} of the check values inside before the "
          f"correction of {band['q_hat']:.1f} {unit}")
    return better


def main() -> None:
    df = load_smard_15min(PARQUET)
    last = df[PRICE_COL].last_valid_index().tz_convert("Europe/Berlin").date()
    check = last - timedelta(days=CHECK_DAYS - 1)
    stop = check - timedelta(days=STOP_DAYS)

    X, y, w, cols = build_dataset(df, _drange(FIRST_DAY, stop - timedelta(days=1)))
    X_stop, y_stop, _, _ = build_dataset(df, _drange(stop, check - timedelta(days=1)))
    X_check, y_check, _, _ = build_dataset(df, _drange(check, last))
    print(f"Train {FIRST_DAY} to {stop - timedelta(days=1)}, stop {stop}, check {check} to {last}")

    models = train(X, y, w, X_stop, y_stop)
    print(f"Error on the {len(y_check) // 96} check days, EUR/MWh:")
    print(f"  same as the day before:   {np.abs(X_check[:, cols.index('de_price__lag_96qh')] - y_check).mean():6.2f}")
    print(f"  linear model:             {linear_mae(X, y, X_check, y_check):6.2f}")
    stored = update_model(models, {
        "model": "xgboost_price_v2",
        "target": "day-ahead price (EUR/MWh)",
        "quantiles": list(QUANTILES),
        "feature_cols": cols,
        "train_window": [str(FIRST_DAY), str(stop - timedelta(days=1))],
        "stop_window": [str(stop), str(check - timedelta(days=1))],
        "check_window": [str(check), str(last)],
        "best_iterations": [models[q].best_iteration for q in QUANTILES],
    }, X_check, y_check, OUT_DIR)
    print(f"Stored the new model in {OUT_DIR}" if stored else "Kept the stored model")


if __name__ == "__main__":
    main()
