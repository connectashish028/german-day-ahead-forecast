"""The drift monitor warns for the production models only, and splits the band by month and hour."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "drift_monitor.py"
spec = importlib.util.spec_from_file_location("_drift_monitor", SCRIPT)
drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drift)


@pytest.mark.parametrize(
    ("column", "warns"),
    [("price_mae_xgb_eur", True), ("price_mae_lstm_eur", False)],
)
def test_warns_only_for_production_model(column, warns, capsys):
    drift._report_drift(pd.DataFrame({column: [60.0] * 14}))
    out = capsys.readouterr().out
    assert "!! ALERT" in out
    assert ("::warning::" in out) == warns


def test_band_coverage_splits_by_month_and_hour():
    low, high = [0.0] * 96, [10.0] * 96
    days = {
        "2026-05-31": {"price": [low, low, high, [5.0] * 4 + [11.0] * 92, low]},  # only hour 0 inside
        "2026-06-01": {"price": [low, low, high, [0.0] * 48 + [10.0] * 48, low]},  # the edges are inside
        "2026-06-02": {"price": [low, low, high, [None] + [5.0] * 95, low]},  # not complete: left out
    }
    log = drift.band_coverage(days)
    assert log.groupby("month")["inside"].mean().to_dict() == {"2026-05": 4 / 96, "2026-06": 1.0}
    assert log.groupby("hour")["inside"].mean().to_dict() == {0: 1.0, **dict.fromkeys(range(1, 24), 0.5)}
