"""Score the production models day by day and draw the README charts.

Outputs:
- docs/data/days.json: per delivery day, the forecast band, the actual values
  and the baseline, in GW (load) and EUR/MWh (price), 96 quarter hours from
  00:00 German time. `score` holds the average error of the model and the
  baseline, or null. docs/index.html, the interactive page, reads this file.
- docs/images/latest-{light,dark}.svg: the latest day with all actual values.
- docs/images/record-{light,dark}.svg: average error per month, model and baseline.

The daily GitHub Action runs this after `data.refresh`. SVG text uses system
fonts, because GitHub blocks web fonts in images.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from loadforecast.backtest import issue_time_for, load_smard_15min, target_index_for
from loadforecast.models.predict import xgboost_load_predict_full, xgboost_price_predict_full

ROOT = Path(__file__).resolve().parents[1]
BERLIN = "Europe/Berlin"
START = date(2026, 5, 18)  # the week the production models went live (commit of 19 May 2026)
CONTEXT = pd.Timedelta(days=120)  # longest look-back of a feature is 90 days
GW = 4 / 1000  # MWh per quarter hour -> GW
# SMARD gets these at about 18:00 on the day before delivery, after the auction at 12:00.
AFTER_AUCTION = ["fc_gen__photovoltaics_and_wind", "fc_cons__residual_load"]
MAX_LOAD_GW = 120  # German load stays below about 85 GW; a higher value is a source fault

# Per series: unit factor, decimals, forecast, actual column, baseline column, baseline shift.
SERIES = {
    "load": (GW, 2, xgboost_load_predict_full, "actual_cons__grid_load", "fc_cons__grid_load", 0),
    "price": (1, 1, xgboost_price_predict_full, "price__germany_luxembourg", "price__germany_luxembourg", 1),
}
TITLES = {
    "load": ("Load, GW", "Baseline: forecast of the grid operator"),
    "price": ("Day-ahead price, EUR/MWh", "Baseline: same price as the day before"),
}
LIGHT = {"ink": "#16202c", "muted": "#5b6672", "grid": "#e6e9ed", "axis": "#b9c0c8",
         "model": "#257de0", "base": "#8a94a0", "bar": "#a9b2bc", "bg": "#ffffff"}
DARK = {"ink": "#efefef", "muted": "#a5adb6", "grid": "#2b3138", "axis": "#4b535c",
        "model": "#58a3f3", "base": "#8b949e", "bar": "#6e7781", "bg": "#0d1117"}


def _values(series, factor: float, decimals: int) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v) * factor, decimals) for v in series]


def before_auction(df: pd.DataFrame, delivery_start: pd.Timestamp) -> pd.DataFrame:
    """Return `df` without the forecasts for the delivery day that appear after the auction."""
    out = df.copy()
    out.loc[delivery_start:, [c for c in AFTER_AUCTION if c in out]] = np.nan
    return out


def update_days(days: dict, df: pd.DataFrame, today: date, series: dict = SERIES) -> dict:
    """Return `days` from START to tomorrow.

    A forecast uses only inputs that are public before the auction, at any run time.
    It is final once its day is over: a later model may have seen that day in training.
    Actual values and baselines always come from `df`, because the source revises them.
    """
    out = {}
    # One lookup for the whole period; a lookup per day in the full table takes minutes.
    grid = pd.date_range(target_index_for(START)[0] - pd.Timedelta(days=1),
                         target_index_for(today + timedelta(days=1))[-1], freq="15min")
    recent = df[sorted({c for *_, a, b, _ in series.values() for c in (a, b)})].reindex(grid)
    for i in range((today - START).days + 2):
        day = START + timedelta(days=i)
        issue, index = issue_time_for(day), target_index_for(day)
        entry = {}
        for name, (factor, decimals, predict, actual, base, shift) in series.items():
            band = days.get(str(day), {}).get(name, [])[:3]
            if day >= today - timedelta(days=1) or not band or None in band[1]:
                try:
                    fc = predict(before_auction(df.loc[issue - CONTEXT: index[-1]], index[0]), issue)
                except (KeyError, ValueError) as err:
                    print(f"  {day} {name}: no forecast ({err})")
                    fc = pd.DataFrame(np.nan, index=index, columns=["p10", "p50", "p90"])
                band = [_values(fc[q], factor, decimals) for q in ("p10", "p50", "p90")]
            entry[name] = [
                *band,
                _values(recent.loc[index[0]:index[-1], actual], factor, decimals),
                _values(recent[base].shift(96 * shift).loc[index[0]:index[-1]], factor, decimals),
            ]
        out[str(day)] = entry
    return out


def score(days: dict, name: str) -> pd.DataFrame:
    """Average error of the model and the baseline, one row per day with all values."""
    rows = {}
    for day, entry in days.items():
        _, p50, _, actual, base = (np.array(v, dtype=float) for v in entry[name])
        if np.isnan([p50, actual, base]).any() or (name == "load" and actual.max() > MAX_LOAD_GW):
            continue
        rows[day] = (np.abs(p50 - actual).mean(), np.abs(base - actual).mean())
    return pd.DataFrame.from_dict(rows, orient="index", columns=["model", "baseline"])


def faulty_load_days(days: dict) -> list[str]:
    return [d for d, e in days.items() if any(v and v > MAX_LOAD_GW for v in e["load"][3])]


# --- Drawing -------------------------------------------------------------

def _nice(day: str) -> str:
    d = date.fromisoformat(day)
    return f"{d.day} {d:%B %Y}"


def _ticks(lo: float, hi: float) -> list[float]:
    raw = (hi - lo) / 4 or 1
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    first, last = int(np.floor(lo / step)), int(np.ceil(hi / step))
    return [round(i * step, 4) for i in range(first, last + 1)]


def _text(x, y, s, size, fill, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def _svg(height: int, label: str, parts: list[str], c: dict) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" role="img" '
            f'aria-label="{label}" font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, '
            f'Helvetica, Arial, sans-serif"><rect width="860" height="{height}" fill="{c["bg"]}"/>'
            + "\n".join(parts) + "</svg>\n")


def _y_axis(ticks, x0, w, y, c) -> list[str]:
    parts = []
    for i, t in enumerate(ticks):
        parts.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{y(t):.1f}" y2="{y(t):.1f}" '
                     f'stroke="{c["axis"] if i == 0 else c["grid"]}"/>')
        parts.append(_text(x0 - 8, y(t) + 4, f"{t:g}", 12, c["muted"], "end"))
    return parts


def draw_latest(days: dict, c: dict) -> str:
    """Forecast band, model, baseline and actual values of the latest complete day."""
    day = max(set(score(days, "load").index) & set(score(days, "price").index))
    parts = [_text(0, 24, "The latest forecast against what happened", 20, c["ink"], weight=700),
             _text(0, 48, f"Latest day with all actual values: {_nice(day)}. German time.", 14, c["muted"])]
    x = 0
    for name, color, dash in (("Actual", c["ink"], ""), ("Model", c["model"], ""),
                              ("P10–P90 band", None, ""), ("Baseline", c["base"], "5 4")):
        parts.append(
            f'<line x1="{x}" x2="{x + 22}" y1="72" y2="72" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
            if color else f'<rect x="{x}" y="66" width="22" height="12" rx="2" fill="{c["model"]}" fill-opacity="0.2"/>')
        parts.append(_text(x + 29, 77, name, 13, c["ink"]))
        x += 55 + len(name) * 7.4
    index = target_index_for(date.fromisoformat(day))
    for j, (name, (title, sub)) in enumerate(TITLES.items()):
        x0, w = 36 + j * 444, 380
        p10, p50, p90, actual, base = days[day][name]
        ticks = _ticks(min(map(min, days[day][name])), max(map(max, days[day][name])))

        def px(i, x0=x0, w=w):
            return x0 + i / (len(index) - 1) * w

        def py(v, ticks=ticks):
            return 400 - (v - ticks[0]) / (ticks[-1] - ticks[0]) * 250

        def path(points, px=px, py=py):
            return "M" + "L".join(f"{px(i):.1f} {py(v):.1f}" for i, v in points)

        parts += [_text(x0 - 36, 112, title, 14, c["ink"], weight=600), _text(x0 - 36, 130, sub, 12, c["muted"])]
        parts += _y_axis(ticks, x0, w, py, c)
        for hour in (0, 6, 12, 18):
            at = (pd.Timestamp(f"{day} {hour:02d}:00", tz=BERLIN) - index[0]) / pd.Timedelta("15min")
            parts.append(_text(px(at), 419, f"{hour:02d}:00", 12, c["muted"], "middle" if hour else "start"))
        outline = list(enumerate(p90)) + list(enumerate(p10))[::-1]
        parts.append(f'<path d="{path(outline)}Z" fill="{c["model"]}" fill-opacity="0.16"/>')
        for values, color, width, dash in ((base, c["base"], 2, "5 4"), (actual, c["ink"], 2, ""),
                                           (p50, c["model"], 2.5, "")):
            parts.append(f'<path d="{path(enumerate(values))}" fill="none" stroke="{color}" '
                         f'stroke-width="{width}" stroke-dasharray="{dash}"/>')
    parts.append(_text(0, 446, "Data: SMARD. The daily job redraws this chart.", 12, c["muted"]))
    return _svg(456, f"Forecast and actual values for load and price on {_nice(day)}", parts, c)


def draw_record(days: dict, c: dict) -> str:
    """Average error per month, model against baseline, for the last 12 months."""
    parts = [_text(0, 24, "The model’s record, month by month", 20, c["ink"], weight=700),
             _text(0, 48, "Average error per month, lower is better. Inputs: only data that is public before the auction.", 14, c["muted"])]
    for x, name, color in ((0, "Model", c["model"]), (80, "Baseline", c["bar"])):
        parts += [f'<rect x="{x}" y="64" width="12" height="12" rx="2" fill="{color}"/>',
                  _text(x + 18, 75, name, 13, c["ink"])]
    for j, (name, (title, _)) in enumerate(TITLES.items()):
        x0, w = 36 + j * 444, 380
        errors = score(days, name)
        months = errors.groupby(errors.index.str[:7]).mean().tail(12)
        errors = errors[errors.index >= months.index[0]]
        change = 100 * (errors["model"].mean() / errors["baseline"].mean() - 1)
        summary = (f"Model {abs(change):.0f} % {'lower' if change < 0 else 'higher'}, "
                   f"{len(errors)} days to {_nice(errors.index[-1])}")
        ticks = _ticks(0, months.to_numpy().max())

        def py(v, ticks=ticks):
            return 310 - v / ticks[-1] * 165

        parts += [_text(x0 - 36, 106, title, 14, c["ink"], weight=600), _text(x0 - 36, 124, summary, 12, c["muted"])]
        parts += _y_axis(ticks, x0, w, py, c)
        slot = w / len(months)
        bar = min(13, slot * 0.36)
        for i, (month, row) in enumerate(months.iterrows()):
            mid = x0 + (i + 0.5) * slot
            for left, value, color in ((mid - bar - 1, row["model"], c["model"]), (mid + 1, row["baseline"], c["bar"])):
                parts.append(f'<rect x="{left:.1f}" y="{py(value):.1f}" width="{bar:.1f}" '
                             f'height="{310 - py(value):.1f}" rx="2" fill="{color}"/>')
            parts.append(_text(mid, 328, f"{date.fromisoformat(month + '-01'):%b}", 12, c["ink"], "middle"))
    faulty = ", ".join(map(_nice, faulty_load_days(days)))
    if faulty:
        parts.append(_text(0, 350, f"Not in the load record, because the source holds an impossible value: {faulty}.", 12, c["muted"]))
    return _svg(360, "Average error per month, model against baseline, for load and price", parts, c)


def main(root: Path = ROOT, parquet: Path = ROOT / "smard_merged_15min.parquet") -> None:
    data = root / "docs/data/days.json"
    images = root / "docs/images"
    days = json.loads(data.read_text(encoding="utf-8")) if data.exists() else {}
    days = update_days(days, load_smard_15min(parquet), datetime.now(ZoneInfo(BERLIN)).date())

    errors = {name: score(days, name).round(3) for name in SERIES}
    for day, entry in days.items():
        entry["score"] = {n: e.loc[day].tolist() if day in e.index else None for n, e in errors.items()}

    for folder in (data.parent, images):
        folder.mkdir(parents=True, exist_ok=True)
    # One line per day keeps the daily diff small. The rename keeps the old file if the write fails.
    lines = ",\n".join(f'"{d}":{json.dumps(e, separators=(",", ":"))}' for d, e in days.items())
    tmp = data.with_suffix(".tmp")
    tmp.write_text("{\n" + lines + "\n}\n", encoding="utf-8")
    tmp.replace(data)
    for theme, colors in (("light", LIGHT), ("dark", DARK)):
        (images / f"latest-{theme}.svg").write_text(draw_latest(days, colors), encoding="utf-8")
        (images / f"record-{theme}.svg").write_text(draw_record(days, colors), encoding="utf-8")
    print(f"Wrote {data} ({len(days)} days) and 4 charts")


if __name__ == "__main__":
    main()
