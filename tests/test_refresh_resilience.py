"""The daily refresh must survive an outage or rate limit at one provider.

HTTP is mocked, so these run offline in CI.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from loadforecast.data import refresh as refresh_mod
from loadforecast.data.schema import COLUMN_BY_NAME, COLUMNS
from loadforecast.data.sources import energy_charts, smard_api

START = pd.Timestamp("2026-12-26 00:00", tz="UTC")
END = pd.Timestamp("2026-12-27 00:00", tz="UTC")
PRICE = COLUMN_BY_NAME["price__germany_luxembourg"]


def _response(status: int, payload: dict | None = None):
    r = requests.Response()
    r.status_code = status
    r.json = lambda: payload
    return r


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(energy_charts, "_DOWN", set())
    monkeypatch.setattr(energy_charts, "time", SimpleNamespace(sleep=lambda _s: None))
    energy_charts._public_power_payload.cache_clear()
    yield
    energy_charts._public_power_payload.cache_clear()


def _mock_get(monkeypatch, responder):
    calls: list[str] = []

    def fake_get(url, **_kw):
        calls.append(url)
        return responder(url)

    monkeypatch.setattr(energy_charts.requests, "get", fake_get)
    return calls


def test_outage_stops_calling_the_endpoint(monkeypatch):
    def timeout(_url):
        raise requests.ReadTimeout("read timed out")

    calls = _mock_get(monkeypatch, timeout)
    for _ in range(5):
        with pytest.raises(RuntimeError):
            energy_charts._request("price", {})
    assert len(calls) == 4, "one round of retries, then fail fast"


def test_rate_limit_does_not_mark_endpoint_down(monkeypatch):
    _mock_get(monkeypatch, lambda _u: _response(429))
    with pytest.raises(RuntimeError, match="429"):
        energy_charts._request("price", {})
    assert not energy_charts._DOWN


def test_bad_request_is_not_retried_or_marked_down(monkeypatch):
    calls = _mock_get(monkeypatch, lambda _u: _response(404))
    with pytest.raises(RuntimeError, match="404"):
        energy_charts._request("price", {})
    assert len(calls) == 1
    assert not energy_charts._DOWN


def test_generation_columns_share_one_request(monkeypatch):
    gen = [c for c in COLUMNS if c.fetch_kwargs.get("endpoint") == "public_power"]
    payload = {
        "unix_seconds": [int(START.timestamp())],
        "production_types": [
            {"name": c.fetch_kwargs["production_type"], "data": [400.0]} for c in gen
        ],
    }
    calls = _mock_get(monkeypatch, lambda _u: _response(200, payload))
    for c in gen:
        assert energy_charts.fetch(c, START, END).iloc[0] == 100.0
    assert len(gen) == 11
    assert len(calls) == 1


def test_price_is_not_carried_into_an_unpublished_hour(monkeypatch):
    # Hourly observations for 00:00 and 01:00, nothing after.
    payload = {
        "unix_seconds": [int(START.timestamp()), int(START.timestamp()) + 3600],
        "price": [10.0, 20.0],
    }
    _mock_get(monkeypatch, lambda _u: _response(200, payload))
    s = energy_charts.fetch(PRICE, START, END)
    assert s.iloc[:8].tolist() == [10.0] * 4 + [20.0] * 4

    # 15-min data that ends on the hour: the next hour must stay empty.
    payload["unix_seconds"] = [int(START.timestamp()) + 900 * i for i in range(4)]
    payload["price"] = [1.0, 2.0, 3.0, 4.0]
    s = energy_charts.fetch(PRICE, START, END)
    assert s.iloc[4:].isna().all()


def _broken(*_a, **_k):
    raise RuntimeError("primary down")


def _empty(*_a, **_k):
    return pd.Series(dtype="float64")


@pytest.mark.parametrize("primary", [_broken, _empty])
def test_fallback_is_used_when_primary_fails_or_is_empty(monkeypatch, primary):
    idx = pd.date_range(START, END, freq="15min", inclusive="left")
    seen: list[int] = []

    def fake_filter(filter_id, *_a, **_k):
        seen.append(filter_id)
        return pd.Series(42.0, index=idx)

    monkeypatch.setattr(energy_charts, "fetch", primary)
    monkeypatch.setattr(smard_api, "_fetch_filter", fake_filter)
    s = refresh_mod.fetch_column(PRICE, START, END)
    assert seen == [4169]
    assert s.name == PRICE.name
    assert (s == 42.0).all()


def test_empty_fallback_is_an_error(monkeypatch):
    monkeypatch.setattr(energy_charts, "fetch", _broken)
    monkeypatch.setattr(smard_api, "_fetch_filter", _empty)
    with pytest.raises(RuntimeError, match="primary down.*no values"):
        refresh_mod.fetch_column(PRICE, START, END)


def test_fallback_with_a_failed_chunk_is_an_error(monkeypatch):
    old, new = (int((START + pd.Timedelta(days=d)).timestamp() * 1000) for d in (-3, 0))

    def responder(url):
        if "index_" in url:
            return _response(200, {"timestamps": [old, new]})
        if url.endswith(f"_{new}.json"):
            return _response(503)
        return _response(200, {"series": [[old, 1.0]]})

    monkeypatch.setattr(smard_api, "time", SimpleNamespace(sleep=lambda _s: None))
    _mock_get(monkeypatch, responder)
    start = START - pd.Timedelta(days=3)
    with pytest.raises(requests.HTTPError):
        smard_api.fetch_fallback(PRICE, start, END)
    # The primary use of this source keeps what it could get.
    load = COLUMN_BY_NAME["actual_cons__grid_load"]
    assert smard_api.fetch(load, start, END).tolist() == [1.0]


def test_every_required_forecast_and_price_has_a_fallback():
    for name in refresh_mod.REQUIRED - {"actual_cons__grid_load"}:
        assert COLUMN_BY_NAME[name].smard_fallback is not None


def test_refresh_never_replaces_known_values_with_nan(tmp_path, monkeypatch):
    path = tmp_path / "p.parquet"
    old_idx = pd.date_range(START, periods=8, freq="15min", name="timestamp")
    pd.DataFrame({"b": 1.0, "a": 1.0, "gone": 1.0}, index=old_idx).to_parquet(path)

    cols = [SimpleNamespace(name=n, source="x") for n in ("a", "b", "gone")]
    new_idx = old_idx[4:].append(pd.date_range(old_idx[-1], periods=3, freq="15min")[1:])

    def fake_fetch(col, _s, _e):
        if col.name == "gone":
            raise RuntimeError("down")
        s = pd.Series(2.0, index=new_idx, name=col.name)
        if col.name == "a":
            s.iloc[0] = float("nan")
        return s

    monkeypatch.setattr(refresh_mod, "COLUMNS", cols)
    monkeypatch.setattr(refresh_mod, "fetch_column", fake_fetch)
    result = refresh_mod.refresh(path, start=old_idx[4], through=END)

    out = pd.read_parquet(path)
    assert list(out.columns) == ["b", "a", "gone"]
    assert result["new_rows"] == 2
    assert out["b"].tolist() == [1.0] * 4 + [2.0] * 6
    assert out["a"].tolist() == [1.0] * 5 + [2.0] * 5
    assert out["gone"].notna().sum() == 8
