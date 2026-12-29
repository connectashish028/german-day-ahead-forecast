"""A city without weather values must not pull the German average towards zero."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadforecast.data.sources.open_meteo import CITIES, VARS, _population_weighted
from loadforecast.features.calendar import BUNDESLAND_POPULATION

HOURS = pd.date_range("2026-12-30", periods=3, freq="h", tz="UTC")
TEMPERATURE = {"berlin": 1.0, "hamburg": 2.0, "munich": -4.0, "cologne": 6.0, "frankfurt": 5.0, "stuttgart": 3.0}


def _cities() -> dict[str, pd.DataFrame]:
    return {c: pd.DataFrame(TEMPERATURE[c], index=HOURS, columns=list(VARS)) for c in CITIES}


def _expected(cities: list[str]) -> float:
    weights = [BUNDESLAND_POPULATION[CITIES[c]["land"]] for c in cities]
    return float(np.average([TEMPERATURE[c] for c in cities], weights=weights))


def test_missing_city_leaves_the_average_of_the_others(capsys):
    cities = _cities()
    cities["cologne"].loc[HOURS[1], "temperature_2m"] = np.nan
    everyone, others = _expected(list(CITIES)), _expected([c for c in CITIES if c != "cologne"])

    out = _population_weighted(cities)

    assert out["temperature_2m"].tolist() == pytest.approx([everyone, others, everyone])
    assert out["cloud_cover"].tolist() == pytest.approx([everyone] * 3)
    assert capsys.readouterr().out.splitlines() == [
        "  temperature_2m: no value from cologne in 1 hour(s), average of the other cities"
    ]


def test_hour_without_any_city_is_missing_and_not_zero(capsys):
    cities = _cities()
    for frame in cities.values():
        frame.loc[HOURS[2]] = np.nan

    out = _population_weighted(cities)

    assert out.isna().all(axis=1).tolist() == [False, False, True]
    assert capsys.readouterr().out == ""
