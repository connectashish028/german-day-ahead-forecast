"""The daily freshness check: which day it checks, and when data are too old."""
from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_tomorrow_predict.py"
spec = importlib.util.spec_from_file_location("_smoke_tomorrow_predict", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


@pytest.mark.parametrize(
    ("berlin_time", "expected"),
    [
        ("2026-12-16 00:52", date(2026, 12, 16)),  # started after midnight
        ("2026-12-16 10:59", date(2026, 12, 16)),
        ("2026-12-16 11:00", date(2026, 12, 17)),
        ("2026-12-31 20:00", date(2027, 1, 1)),
        ("2026-07-01 11:00", date(2026, 7, 2)),  # summer time
    ],
)
def test_target_day(berlin_time, expected):
    now = pd.Timestamp(berlin_time, tz="Europe/Berlin").tz_convert("UTC")
    assert smoke.target_day(now) == expected


NOW = pd.Timestamp("2026-12-29 12:00", tz="UTC")


@pytest.mark.parametrize(
    ("newest_value", "expected"),
    [
        ("2026-12-27 12:00", None),  # exactly at the limit
        ("2026-12-27 11:00", "data: newest actual load is 49 h old"),
        (None, "data: no actual load at all"),
    ],
)
def test_stale_load_ignores_empty_rows_at_the_end(newest_value, expected):
    # The parquet index always runs about 2 days ahead of the actuals.
    load = pd.Series(np.nan, index=pd.date_range("2026-12-26", "2026-12-31", freq="15min", tz="UTC"))
    if newest_value:
        load.loc[:pd.Timestamp(newest_value, tz="UTC")] = 50_000.0
    assert smoke.stale_load(load, NOW) == expected
