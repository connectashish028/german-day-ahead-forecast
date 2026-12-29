"""Issue time and target day stay correct on the days around a clock change."""
from datetime import date

import pandas as pd
import pytest

from loadforecast.backtest import issue_time_for
from loadforecast.backtest.baselines import tso_baseline_predict
from loadforecast.features.build import _delivery_target_index

DAYS = [date(2026, 3, 28), date(2026, 3, 29), date(2026, 3, 30), date(2026, 10, 24), date(2026, 10, 25), date(2026, 10, 26)]


@pytest.mark.parametrize("day", DAYS)
def test_issue_time_is_noon_on_the_day_before(day):
    noon = pd.Timestamp(day.year, day.month, day.day - 1, 12, tz="Europe/Berlin")
    assert issue_time_for(day) == noon


@pytest.mark.parametrize("day", DAYS)
def test_target_starts_at_midnight_of_the_delivery_day(day):
    issue = pd.Timestamp(day.year, day.month, day.day - 1, 12, tz="Europe/Berlin").tz_convert("UTC")
    midnight = pd.Timestamp(day, tz="Europe/Berlin")
    df = pd.DataFrame({"fc_cons__grid_load": 1.0}, index=pd.date_range(issue, periods=400, freq="15min"))
    assert _delivery_target_index(issue)[0] == midnight
    assert tso_baseline_predict(df, issue).index[0] == midnight
