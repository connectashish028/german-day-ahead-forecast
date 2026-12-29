"""The README charts and numbers come from docs/data/days.json."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render_readme", ROOT / "scripts/render_readme.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def _day(p50=50.0, actual=50.0, baseline=50.0):
    return [[v] * 96 for v in (p50 - 2, p50, p50 + 2, actual, baseline)]


@pytest.fixture
def days():
    return {f"2026-06-{d:02d}": {"load": _day(51, 50, 53), "price": _day(-10, 0, 20)} for d in (1, 2, 3)}


@pytest.fixture(scope="module")
def stored():
    return json.loads((ROOT / "docs/data/days.json").read_text(encoding="utf-8"))


def test_score_is_the_average_absolute_error(days):
    assert rr.score(days, "load").to_dict("index")["2026-06-01"] == {"model": 1.0, "baseline": 3.0}
    assert rr.score(days, "price").to_dict("index")["2026-06-01"] == {"model": 10.0, "baseline": 20.0}


def test_score_leaves_out_incomplete_and_impossible_days(days):
    days["2026-06-02"]["load"][3][40] = None
    days["2026-06-03"]["load"][3][40] = 4315.7
    assert list(rr.score(days, "load").index) == ["2026-06-01"]
    assert rr.faulty_load_days(days) == ["2026-06-03"]


@pytest.mark.parametrize("name", ["load", "price"])
def test_latest_chart_uses_the_latest_complete_day(days, name):
    days["2026-06-03"][name][3][95] = None
    assert "2 June 2026" in rr.draw_latest(days, rr.LIGHT)


@pytest.mark.parametrize("draw", [rr.draw_latest, rr.draw_record])
@pytest.mark.parametrize("colors", [rr.LIGHT, rr.DARK])
def test_charts_are_valid_svg_without_gaps(days, draw, colors):
    svg = draw(days, colors)
    ElementTree.fromstring(svg)
    assert not re.search(r"nan|None|inf", svg)


def test_hour_labels_follow_german_time_on_a_clock_change(days):
    """25 October 2026 has two hours from 02:00 to 03:00, so 06:00 is quarter hour 28."""
    svg = rr.draw_latest({"2026-10-25": copy.deepcopy(days["2026-06-01"])}, rr.LIGHT)
    x = float(re.search(r'x="([\d.]+)"[^>]*>06:00<', svg).group(1))
    assert x == pytest.approx(36 + 28 / 95 * 380, abs=0.1)


def _frame(until="2026-05-20 22:00"):
    index = pd.date_range("2026-05-15", until, freq="15min", tz="UTC", inclusive="left")
    return pd.DataFrame({"actual_cons__grid_load": 12500.0, "fc_cons__grid_load": 12000.0,
                         "price__germany_luxembourg": np.arange(len(index), dtype=float)}, index=index)


def _forecasts(calls):
    """SERIES with fakes that count their calls."""
    def fake(name):
        def predict(df, issue):
            day = (issue.tz_convert("Europe/Berlin") + pd.Timedelta(days=1)).date()
            calls.append((name, str(day)))
            return pd.DataFrame(12250.0, index=rr.target_index_for(day), columns=["p10", "p50", "p90"])
        return predict
    return {k: (*v[:2], fake(k), *v[3:]) for k, v in rr.SERIES.items()}


def test_update_converts_units_and_takes_the_price_of_the_day_before():
    out = rr.update_days({}, _frame(), date(2026, 5, 19), _forecasts([]))
    assert list(out) == ["2026-05-18", "2026-05-19", "2026-05-20"]
    load, price = out["2026-05-18"]["load"], out["2026-05-18"]["price"]
    assert [row[0] for row in load] == [49.0, 49.0, 49.0, 50.0, 48.0]
    assert price[3][0] - price[4][0] == 96


def test_update_keeps_finished_forecasts_and_refreshes_actual_values():
    calls = []
    first = rr.update_days({}, _frame(), date(2026, 5, 20), _forecasts([]))
    first["2026-05-18"]["load"][1] = [40.0] * 96
    first["2026-05-18"]["load"][3] = [None] * 96
    again = rr.update_days(first, _frame(), date(2026, 5, 20), _forecasts(calls))
    assert again["2026-05-18"]["load"][1] == [40.0] * 96
    assert again["2026-05-18"]["load"][3] == [50.0] * 96
    assert {d for _, d in calls} == {"2026-05-19", "2026-05-20", "2026-05-21"}


def test_missing_actual_values_are_null_and_not_zero():
    out = rr.update_days({}, _frame(until="2026-05-19 10:00"), date(2026, 5, 19), _forecasts([]))
    assert out["2026-05-19"]["load"][3][-1] is None


@pytest.mark.parametrize("name", ["load", "price"])
def test_stored_scores_match_the_stored_values(stored, name):
    """docs/index.html shows these scores and does not calculate its own."""
    scores = {d: e["score"][name] for d, e in stored.items() if e["score"][name]}
    expected = rr.score(stored, name)
    assert list(scores) == list(expected.index)
    np.testing.assert_allclose(list(scores.values()), expected, atol=0.0006)


def test_readme_numbers_match_the_data(stored):
    """The README states a fixed period. The source can still revise values, so 1 point is allowed."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    period = {d: e for d, e in stored.items() if d <= "2026-12-27"}
    stated = [int(n) * (1 if word == "higher" else -1)
              for n, word in re.findall(r"\*\*(\d+) % (lower|higher)\*\*", text)]
    held = [int(n) for n in re.search(r"\*\*(\d+) %\*\* load, \*\*(\d+) %\*\* price", text).groups()]
    for name, change, inside in zip(("load", "price"), stated, held, strict=True):
        errors = rr.score(period, name)
        assert 100 * (errors["model"].mean() / errors["baseline"].mean() - 1) == pytest.approx(change, abs=1)
        p10, _, p90, actual, _ = (np.concatenate([period[d][name][i] for d in errors.index]) for i in range(5))
        assert 100 * ((actual >= p10) & (actual <= p90)).mean() == pytest.approx(inside, abs=1)


def test_forecast_gets_no_input_from_after_the_auction():
    seen = []

    def predict(df, issue):
        seen.append(df)
        return pd.DataFrame(1.0, index=rr.target_index_for(date(2026, 5, 18)), columns=["p10", "p50", "p90"])

    frame = _frame().assign(fc_gen__photovoltaics_and_wind=1.0, fc_cons__residual_load=1.0)
    rr.update_days({}, frame, date(2026, 5, 17), {"load": (*rr.SERIES["load"][:2], predict, *rr.SERIES["load"][3:])})
    start = pd.Timestamp("2026-05-18", tz="Europe/Berlin")
    late = seen[0][rr.AFTER_AUCTION]
    assert late.loc[start:].isna().all(axis=None)
    assert late.loc[: start - pd.Timedelta("15min")].notna().all(axis=None)
    assert seen[0].loc[start:, "fc_cons__grid_load"].notna().all()


def test_the_daily_job_runs_the_script_and_commits_its_files():
    job = (ROOT / ".github/workflows/daily_refresh.yml").read_text(encoding="utf-8")
    assert "python scripts/render_readme.py" in job
    assert "docs/data/days.json docs/images/*.svg" in job
