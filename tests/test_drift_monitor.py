"""The drift monitor warns on the run page for the production models only."""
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
