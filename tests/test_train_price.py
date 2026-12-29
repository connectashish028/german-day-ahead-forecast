"""The training script replaces the stored price model only for a better one."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_xgboost_price.py"
spec = importlib.util.spec_from_file_location("_train_price", SCRIPT)
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

RNG = np.random.default_rng(0)
X = RNG.uniform(0, 10, size=(960, 2)).astype(np.float32)
Y = (20 * X[:, 0] + RNG.normal(size=960)).astype(np.float32)
META = {"check_window": ["2026-01-01", "2026-01-28"]}


def _models(noise: float) -> dict:
    """Models of the same prices with more or less noise in the training target."""
    y = Y + noise * RNG.normal(size=len(Y)).astype(np.float32)
    return tp.train(X, y, np.ones(len(Y)), X, y)


@pytest.fixture(scope="module")
def good():
    return _models(0)


@pytest.fixture(scope="module")
def bad():
    return _models(200)


def _stored(folder: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in folder.iterdir() if f.name != "conformal.json"}


def test_better_model_replaces_the_stored_one(tmp_path, good, bad):
    assert tp.update_model(bad, META, X, Y, tmp_path)
    before = _stored(tmp_path)
    assert tp.update_model(good, META, X, Y, tmp_path)
    assert all(_stored(tmp_path)[name] != content for name, content in before.items())


def test_worse_model_changes_only_the_band(tmp_path, good, bad):
    prices = Y + 5 * RNG.normal(size=len(Y))  # outside the narrow band of the stored model
    tp.update_model(good, META, X, prices, tmp_path)
    before = _stored(tmp_path)
    (tmp_path / "conformal.json").write_text("old")
    assert not tp.update_model(bad, META, X, prices, tmp_path)
    assert _stored(tmp_path) == before
    stored_band, bad_band = (tp.fit_band(prices, *tp.predict(m, X)[:, [0, 2]].T)["q_hat"] for m in (good, bad))
    assert stored_band != bad_band
    assert json.loads((tmp_path / "conformal.json").read_text())["q_hat"] == pytest.approx(stored_band)


def test_equal_model_is_not_stored(tmp_path, good):
    tp.update_model(good, META, X, Y, tmp_path)
    assert not tp.update_model(good, META, X, Y, tmp_path)


@pytest.mark.parametrize(("half_width", "correction"), [(5, 0), (0.5, pytest.approx(0.3, abs=0.01))])
def test_band_gets_wider_but_never_narrower(half_width, correction):
    y = np.linspace(-1, 1, 1001)
    assert tp.fit_band(y, np.full(1001, -half_width), np.full(1001, half_width))["q_hat"] == correction


def test_linear_mae_is_low_for_linear_prices():
    x, y = np.tile(X, (20, 1)), np.tile(Y, 20)
    assert tp.linear_mae(x, y, X[:96], Y[:96]) < 0.2 * np.abs(Y - Y.mean()).mean()
