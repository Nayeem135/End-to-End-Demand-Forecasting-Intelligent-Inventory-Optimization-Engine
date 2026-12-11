# End-to-End Demand Forecasting & Intelligent Inventory Optimization Engine

Forecasts daily demand for every SKU-store pair of the **M5 (Walmart)** dataset, turns the
forecasts into **safety stock, reorder points and order quantities**, and proves the value
by **replaying 12 weeks of unseen demand** through a day-by-day inventory simulation —
served through a FastAPI backend and a React dashboard with a live what-if simulator.

![CI](https://img.shields.io/badge/CI-ruff%20%C2%B7%20mypy%20strict%20%C2%B7%20pytest-brightgreen)
![coverage](https://img.shields.io/badge/coverage-98%25-brightgreen)
![python](https://img.shields.io/badge/python-3.11-blue)

## Results (California, 498 items × 4 stores = 1,961 series, test period 29 Feb – 22 May 2016)

| | Rule of thumb | Moving avg + safety stock | **Forecast-driven (LightGBM)** |
|---|---:|---:|---:|
| Total simulated cost | $279,774 | $65,361 | **$64,524** |
| Fill rate | 84.2 % | 98.6 % | **98.6 %** |
| Orders placed | 14,674 | 3,083 | **3,067** |

* **Inventory optimisation saves 76.9 %** of total cost versus a typical min/max rule while
  lifting the fill rate from 84.2 % to 98.6 %.
* **Better forecasts make the same policy cheaper at every target service level** — by
  ≈ 5 % at an 80 % target, shrinking to 0.7–1.3 % at 95 % and above (1.3 % at the default).
  Measured fairly: both policies are identical except for the forecast. At high targets the
  gain is within the run-to-run sensitivity of a single LightGBM fit, so the robust claim is
  the direction and the trend, not the exact decimal.
* **The gain holds under uncertain lead times**: in 200 Monte Carlo replays of the test
  period with supplier lead times ~ N(7, 2) days, the forecast-driven policy is cheaper than
  the moving average in 95.5 % of replications (mean saving 1.6 %, fill rate 98.6 % for both).
  It is also cheaper under every replenishment rule tested: (s, Q), (s, S), (R, S) and
  newsvendor service levels.
* **LightGBM is the most accurate of seven models**: test WRMSSE 0.833 vs 0.865 (ETS) and
  0.870 (moving average); 89.7 % of actuals fall at or below its P90 forecast (target 90 %).

The full reasoning — including two evaluation pitfalls found and fixed along the way —
is in [docs/methodology.md](docs/methodology.md).

## Dashboard

Screenshots of the running React dashboard (`make run`, http://127.0.0.1:8000) on the
results above.

**Overview** — headline savings, cost breakdown by policy, and the cost / service-level
trade-off of the two optimised policies.

![Overview page](docs/screenshots/overview.png)

**Forecast explorer** — actual sales, the LightGBM forecast with its 80 % interval after
the test cut-off, the moving-average baseline, and the SHAP drivers of that forecast.

![Forecast explorer](docs/screenshots/forecasts.png)

**Inventory** — safety stock, reorder point and order quantity for every SKU-store, the
simulated day-by-day stock level of the selected item under each policy, and the two
studies below (full page).

![Inventory recommendations](docs/screenshots/inventory.png)

*Replenishment rules* — the test period replayed under five ordering rules: (s, Q) with
daily review (the headline policy), (s, S) with S = s + Q, (R, S) with weekly and 28-day
review, and (s, Q) with a per-series newsvendor service level Cu / (Cu + Co). Within each
rule the moving-average and forecast-driven policies are identical except for the forecast,
so the last column isolates the value of the ML forecast: it is cheaper under every rule
(0.6 % to 9.2 %). Served by `GET /api/simulation/policy-comparison`.

![Replenishment-rule comparison](docs/screenshots/inventory_rules.png)

*Robustness: random supplier lead times* — 200 Monte Carlo replays of the test period's
actual demand with lead times ~ N(7, 2) days (rounded, at least 1 day). In each replay all
three policies face the same lead times, so the saving is a paired comparison. The table
shows the mean and the central 90 % of each KPI; the histogram shows the ML saving per
replay (red bars: replays where the moving average was cheaper). The forecast-driven policy
is cheaper in 95.5 % of replays, by 1.58 % on average. Served by
`GET /api/simulation/monte-carlo`.

![Monte Carlo robustness check](docs/screenshots/inventory_monte_carlo.png)

**What-if** — every policy re-computed and the 12-week test period re-simulated live
(here: supplier lead time raised from 7 to 14 days).

![What-if simulator](docs/screenshots/what_if.png)

**Models** — leaderboard of the seven forecasters and global SHAP feature importance.

![Model comparison](docs/screenshots/models.png)

**Streamlit app** (`make app`, http://localhost:8501) — a lighter dashboard that reads the
latest run's Parquet artifacts directly, with no database or API. Its Inventory tab shows the
same two studies, computed with the same functions as the pipeline report
(`inventory_report.md`), so every number matches the React dashboard.

![Streamlit inventory tab](docs/screenshots/streamlit_inventory.png)

## What is inside

| Layer | Highlights |
|---|---|
| **Data** | chunked M5 loader, stratified seeded subset, wide→long, pandera schema validation, synthetic M5-format generator (tests & offline demo) |
| **Features** | calendar, SNAP, events, relative prices; lags ≥ horizon plus horizon-aware *origin* features; leakage proven by tests |
| **Models** | naive, seasonal naive, moving average, Croston, TSB, ETS (statsforecast, conformal intervals); global LightGBM (Tweedie + quantiles) |
| **Evaluation** | rolling-origin backtesting (3 validation + 3 test windows), WRMSSE, RMSSE, MAE, bias, pinball, coverage; SHAP; MLflow tracking |
| **Optimisation** | bias-corrected safety stock from measured lead-time errors, reorder points that follow the daily forecast, EOQ, (s, Q) / (s, S) / (R, S) rules, newsvendor service levels, vectorised lost-sales simulator, Monte Carlo over random lead times, service-level sensitivity |
| **Serving** | PostgreSQL + SQLAlchemy 2 + Alembic, bulk `COPY` publishing, FastAPI with live what-if (< 1 s for ~2,000 series) |
| **Dashboards** | React 19 + TypeScript + Tailwind + Recharts (overview, forecast explorer, inventory, what-if, models) and a Streamlit app over the same results |
| **Engineering** | `mypy --strict`, ruff, 300+ tests incl. real-PostgreSQL integration, 98 % coverage, Docker Compose, GitHub Actions |

## Quick start

Prerequisites: Python 3.11 via [uv](https://docs.astral.sh/uv/), Node 22+, GNU Make (Windows: `winget install ezwinports.make`). Docker is optional.

```bash
uv sync                                  # Python environment
cd frontend && npm ci && npm run build && cd ..
```

**Data.** Put the three M5 files (`sales_train_evaluation.csv`, `calendar.csv`,
`sell_prices.csv`) from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
into `data/raw/` — or run `uv run demand-engine synthetic` for a fully offline synthetic dataset
in the same format.

### Option A — no Docker (recommended for the laptop demo)

```bash
make setup        # uv sync, frontend build, git hooks
make data         # data/raw M5 CSVs -> data/processed/sales.parquet
make train        # 7 models + backtests + inventory simulation (~13 min) + leaderboard.md
make tune         # optional: Optuna tuning of LightGBM (15 trials, logged to MLflow)
make run          # embedded PostgreSQL + publish + API & React dashboard on :8000
make app          # alternative Streamlit dashboard on :8501 (no database needed)
```

Without `make`, the same commands are `uv run demand-engine ingest | run | demo` and
`uv run streamlit run app/streamlit_app.py`. API docs: http://127.0.0.1:8000/docs

### Option B — Docker Compose

```bash
docker compose --profile pipeline run --rm pipeline   # run the pipeline + publish
make docker-up    # Postgres + API + dashboard (http://localhost:8080) + MLflow (http://localhost:5000)
```

### Development

```bash
make lint && make test                     # ruff, mypy --strict, pytest
uv run pre-commit run --all-files          # also runs on every commit after `make setup`
cd frontend && npm run lint && npm run typecheck && npm test
uv run demand-engine serve & (cd frontend && npm run dev)   # hot-reload UI on :5173
```

All settings (subset, horizon, models, costs, lead time, database…) are environment
variables documented in [.env.example](.env.example).

## Repository map

```text
src/demand_engine/   data · features · models · evaluation · optimization · pipelines · api
frontend/            React dashboard
tests/               unit (mirrors src) + integration (PostgreSQL, API, end-to-end)
notebooks/           01_eda (data insights) · 02_results (accuracy, SHAP, inventory value)
docs/figures/        EDA figures for the report (written by 01_eda)
docs/                architecture · methodology · demo script · implementation plan
```

See [docs/architecture.md](docs/architecture.md) for the design and
[docs/demo_script.md](docs/demo_script.md) for the defence walkthrough.

## Data licence

The M5 data belongs to its organisers and Walmart and is used here for academic,
non-commercial purposes under the competition terms. It is not redistributed in this
repository (`data/` is git-ignored).
