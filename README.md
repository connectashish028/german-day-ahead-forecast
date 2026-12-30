# German day-ahead forecast: load and price

[![Daily refresh](https://github.com/connectashish028/german-day-ahead-forecast/actions/workflows/daily_refresh.yml/badge.svg)](https://github.com/connectashish028/german-day-ahead-forecast/actions/workflows/daily_refresh.yml)

Forecasts tomorrow's German power **load** and **price** every day, then scores itself against a public baseline.

**[Open the interactive chart](https://connectashish028.github.io/german-day-ahead-forecast/)** · [Full app](https://german-load-forecast-v1.streamlit.app/) (it can need a minute to wake up)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/latest-dark.svg">
  <img src="docs/images/latest-light.svg" alt="Forecast band, model, baseline and actual values for load and price on the latest complete day" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/record-dark.svg">
  <img src="docs/images/record-light.svg" alt="Average error per month since May 2026, model against baseline, for load and price" width="100%">
</picture>

| Load error against the grid operator | Price error against "same as the day before" | P10–P90 band |
|---|---|---|
| **3 % lower** | **16 % higher** | **70 %** load, **74 %** price |
| 18 May to 27 December 2026. The model is a little better than the public forecast. | 18 May to 27 December 2026. The model does not beat this simple rule yet. | Share of actual values inside the band. It should be 80 %. |

## How it works

- Takes public data from SMARD: load, prices, and the grid operators' forecasts of load, wind and solar power.
- Takes the auction deadline as the cut-off: 12:00 German time on the day before delivery. It uses no load or price from after the cut-off. [A test](tests/test_no_leakage.py) checks this. It also uses no wind or solar forecast that SMARD gets after the cut-off.
- XGBoost gives a middle value and a P10–P90 band for each quarter hour.
- The load model predicts the error of the grid operator's forecast, mainly from its errors of the last days and the weather forecast. The price model predicts the price itself.
- A daily GitHub Action updates the data, scores the last day and redraws the charts.

## Limits

- The load and price records up to the end of December 2026 are from older models. They needed the grid operators' wind and solar forecast, which SMARD gets at about 18:00, six hours after the auction. Without it, the price error was higher than the baseline in every month. The new models do not use it (see "Model results and method").
- The P10–P90 band of the older models is too narrow. In replays, the band of the new load model holds 78 % of the actual values, and 72 % to 88 % in single months.
- The record is calculated after delivery, with only the inputs that are public before the auction. It is not a log of sent forecasts. Actual values that SMARD corrects later make the load error about 1 % lower than live.
- Day-ahead market only: no intraday, no balancing energy.

## More

<details>
<summary><b>Tomorrow's forecast</b></summary>

![Tomorrow's load forecast](docs/images/tomorrow.png)
![Tomorrow's day-ahead price forecast](docs/images/tomorrow_price.png)

</details>

<details>
<summary><b>Model results and method</b></summary>

The test results in this section are too good for the auction, except the replays of the new load and price models. They use the wind, solar and residual load forecasts that SMARD gets in the evening. The same tests with only the inputs from before the auction give:

| | With the evening forecasts | Before the auction |
|---|---|---|
| Load error against the grid operator, 70 days | 21 % lower | 14 % lower |
| Price error against the day before, March and April 2026 | 52 % lower | 12 % higher |
| Battery test, share of the best possible | 97 % | 87 % (day before: 81 %) |

### Load

The production model is XGBoost (`xgboost_load_v2`). It predicts the error of the operator's forecast, with only inputs that are public before the auction. A replay on the data as it was stored each day, 178 days from 29 May to 28 December 2026, with a model trained on data up to April 2026:

| | Average error, MWh per quarter hour |
|---|---|
| **New model** | **382** (22 % lower than the operator) |
| Operator's forecast, corrected by its recent average errors | 433 |
| Model before it (`xgboost_load_v1`) | 482 |
| Operator's forecast | 488 |

The 95 % interval of the difference from the operator is −151 to −65. Two similar versions of the inputs gave 392 and 411, so read the gain as 16 % to 22 %. The inputs and the type of model were partly compared on the same 178 days, so the real gain can be smaller. Without weather data, the error in the replay was 406.

The results below are from older models. Five versions of the LSTM, each with one more feature group. The lagged TSO error gave the largest step. It is also the most important feature of `xgboost_load_v1` (14.9 % of total feature importance).

| Variant | Improvement vs TSO | Δ vs previous |
|---|---|---|
| Calendar only (hour / day-of-week / holiday) | +4.7 % | — |
| + Recent load history | +9.7 % | +5.0 pp |
| **+ Recent forecast error** (`actual − TSO`) | **+23.7 %** | **+13.9 pp** ⭐ |
| + TSO forecast as a decoder feature | +22.9 % | −0.8 pp |
| + Weather (4 NWP variables) | +24.2 % | +1.4 pp |

The operator's recent errors help most. The operator's forecast as a second decoder feature does not help, because the model already predicts the operator's *error*.

The load test has 70 sampled days from January 2025 to April 2026. 26 of them are in January to June 2025, the period that also stopped the training. Without these 26 days the result is 23 % lower error, not 21 %.

### Price

The production model is XGBoost (`xgboost_price_v2`). It uses only inputs that are public before the auction: the operator's load forecast, past load and prices, the price of the day before, and the weather forecast. A replay of its method on the data as it was stored each day, 197 days from June to December 2026 with a new training each month, gives an average error of 32.6 EUR/MWh. The model before it had 47.4, and "same price as the day before" has 41.5. Without weather data for the day there is no forecast.

The older models below, `xgboost_price_v1` and the LSTM, also use wind and solar forecasts that SMARD gets after the auction. The LSTM versions below show how the features came about. On the same test days, XGBoost has the lower error.

| Version | Change | Result on the 61-day Mar–Apr 2026 holdout |
|---|---|---|
| v1 | Encoder = price + load + actual VRE; decoder = TSO load + weather | +18 % MAE vs naive, but **−65 % spread MAE** — median collapse |
| v2 | + `fc_gen__pv+wind` (TSO day-ahead VRE forecast) | +34 % MAE vs naive, spread gap closed to −23 % |
| v3 | + 30 % feature-dropout on `fc_gen` for graceful degradation | Full mode unchanged; degraded mode still beats naive by 19 % — model runs all day, not just after 12:30 |
| **v4** | + Engineered `vre_to_load_ratio` / `vre_percentile`; 3× weight on holidays + Sundays; 0.5× weight on 2022–2023 | **+36 % MAE vs naive on average, +60 % on the worst 10 % of days** |
| v4 + clip | Domain-rule shift on holiday × top-1 % VRE days, calibrated on 2024–2025 (the M10 patch) | May 1, 2026 (−500 €/MWh): MAE 81.8 → 72.8 |

**Battery test.** A 10 MW / 20 MWh battery trades on the middle forecast of each day. It earns 96.9 % of the best possible day-ahead revenue. With "same price as the day before" it earns 81.8 %. The test does not limit the state of charge, so a real battery cannot follow these schedules. Read the numbers as a comparison of price signals, not as income.

The test files hold 29 March 2026 twice, the second time as 30 March, because of a clock-change error that is now corrected.

</details>

<details>
<summary><b>Architecture</b></summary>

```mermaid
flowchart LR
    SMARD_API[SMARD API<br>actuals + price] --> REFRESH
    SMARD_DC[SMARD downloadcenter<br>TSO forecasts] --> REFRESH
    OM[Open-Meteo<br>weather NWP] --> REFRESH

    REFRESH[data.refresh<br>idempotent ingest] --> PARQUET[(merged.parquet)]
    PARQUET --> FEATS[leakage-safe<br>feature engineering]

    FEATS --> XGB_L[Load XGBoost<br>P10/P50/P90<br>production]
    FEATS --> XGB_P[Price XGBoost<br>P10/P50/P90<br>production]
    FEATS --> LSTM[LSTM load + price<br>comparison baseline]

    XGB_L --> DASH[Streamlit dashboard]
    XGB_P --> DASH
    LSTM --> COMP[Architecture<br>justification panel]
    COMP --> DASH
    XGB_L --> API[FastAPI /forecast]
    XGB_P --> API
    PARQUET --> DASH

    XGB_L --> DRIFT[Daily drift monitor<br>all 4 predictors]
    XGB_P --> DRIFT
    LSTM --> DRIFT

    CRON[GitHub Actions<br>daily] --> REFRESH
```

</details>

<details>
<summary><b>Scope and boundaries</b></summary>

The artifact is intentionally focused. Naming what it does not model is part of the read:

- **Markets in scope:** EPEX day-ahead spot only. Continuous intraday and balancing / imbalance markets are not modeled. The same machinery (feature pipeline, quantile heads, leakage tests, drift monitor) extends to intraday with a finer re-issue cadence and intraday-specific features (NWP updates landing through the day, recent imbalance signals).
- **Dispatch policy:** a greedy ranking heuristic (charge the cheapest 24 quarter-hours, discharge the priciest 24), recomputed independently each delivery day — **not an optimiser**. The schedule is not constrained to a realizable state-of-charge path, so the **absolute € is an upper bound**; the **% of perfect-foresight is policy-invariant** (oracle, naive, and model all run the identical greedy, so the ratio is robust). No cycling-degradation cost, no market-impact penalty — the battery is a price-taker. Risk-aware position sizing + an SoC-constrained dispatch are the named next milestones.
- **Forecasting cadence:** single issue at D-1 12:00 Berlin. No intraday re-forecast as new NWP arrives.
- **Revenue stack:** energy arbitrage only. FCR / aFRR / mFRR (capacity + activation) typically dominate a German BESS's actual revenue and are not modeled here.

</details>

<details>
<summary><b>Run it yourself</b></summary>

```bash
conda create -n loadforecast python=3.11 -y
conda activate loadforecast
pip install uv && uv pip install -e ".[dev]"

# 1. Verify install
pytest -q

# 2. Refresh the parquet from public APIs (~5 min)
python -m loadforecast.data.refresh --rebuild --start 2022-01-01

# 3. Train the production XGBoost models (~30 s each)
python scripts/train_xgboost_load.py
python scripts/train_xgboost_price.py

# 4. (Optional) Train the LSTM comparison baseline (~5 min each)
python scripts/train_lstm_quantile.py
python scripts/train_lstm_price_quantile.py
python scripts/calibrate_extreme_clip.py

# 5. Architecture comparison + battery P&L
python scripts/compare_lstm_vs_xgboost_load.py
python scripts/compare_lstm_vs_xgboost_price.py
python scripts/run_battery_pnl.py

# 6. Dashboard
streamlit run dashboards/app.py

# 7. Or hit the inference service
uvicorn loadforecast.serve.api:app
# POST localhost:8000/forecast {"delivery_date": "2026-05-08"}
# POST localhost:8000/forecast/price {"delivery_date": "2026-05-08"}
```

</details>

<details>
<summary><b>Repository layout</b></summary>

```
src/loadforecast/
  data/      # multi-source ingestion (SMARD API, SMARD downloadcenter, Open-Meteo)
  features/  # leakage-safe feature builders (calendar, lags, availability)
  models/    # Keras LSTMs + XGBoost wrappers, windowing, predict functions, extreme-tail clip
  backtest/  # rolling-origin evaluator + TSO + SARIMAX baselines
  serve/     # FastAPI inference service (load + price)
dashboards/  # Streamlit dashboard with LOAD / PRICE views + architecture-justification panel
tests/       # pytest — leakage tests, baseline harness, API smoke
scripts/     # training, refresh, README charts, smoke-check, drift monitor, P&L sim, M10 calibration
model_checkpoints/
  xgboost_load_v2/     # load model (production)
  xgboost_load_v1/     # load model before v2 — for the comparison script
  xgboost_price_v2/    # price model (production)
  xgboost_price_v1/    # price model before v2 — for the comparison scripts
  lstm_quantile_v1/    # LSTM load — comparison baseline
  price_quantile_v4/   # LSTM price — comparison baseline (with extreme_clip.json from M10 era)
docs/index.html        # interactive chart (GitHub Pages)
docs/data/days.json    # forecast, actual values and baseline per day since May 2026
backtest_results/      # holdout CSVs + battery-dispatch P&L + drift_log.csv (live trace)
```

</details>

<details>
<summary><b>Data sources and license</b></summary>

| Source | What | Auth |
|---|---|---|
| [SMARD](https://www.smard.de/) **API** (Bundesnetzagentur) | Total grid load, residual load, day-ahead clearing price, actual generation by source | none |
| **SMARD downloadcenter** (JSON) | TSO day-ahead load forecast, TSO day-ahead PV+wind forecast | none |
| [Open-Meteo](https://open-meteo.com/) | NWP (temperature, solar radiation, wind speed at 100 m, cloud cover; population-weighted across 6 German load centres) | none |

The production models and the LSTM models use the weather data.

Code: MIT. Data: CC BY 4.0.

</details>
