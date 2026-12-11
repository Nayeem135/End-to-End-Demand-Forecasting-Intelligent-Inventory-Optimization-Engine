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
results above, signed in as an analyst.

**Front page** — a first-time visitor lands on a public page that explains the whole
project before asking for an account. It covers how it works (ingest → forecast → optimise →
simulate), the five dashboard features with an illustration each, the latest results, the
before/after benefits and who they help, the tech stack, reproducibility, and an FAQ. The
sign-in form sits in the hero. The page makes no API calls until someone signs in, so the
result tiles stay locked until then. Signed-in users see the live headline numbers of the
latest run there, and reach the page from **About the project** in the sidebar (`/about`).

![Front page](docs/screenshots/landing.png)

<details>
<summary>The whole front page</summary>

![Whole front page](docs/screenshots/landing_full.png)

</details>

**Sign-in** — every dashboard page needs an account (see [API access](#api-access)); opening
one without a session shows this screen, with a link back to the front page. A wrong password
shows the API's message; after signing in the dashboard opens the page that was requested,
stays signed in across a reload until the token expires (60 min by default), and returns
here if the API rejects the token. The signed-in user and a **Log out** button sit at the top
of the sidebar.

![Sign-in page](docs/screenshots/login.png)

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
| **Serving** | PostgreSQL (local or Neon) + SQLAlchemy 2 + Alembic, bulk `COPY` publishing, FastAPI with live what-if (< 1 s for ~2,000 series), JWT login with admin / analyst roles, optional email sign-up with Neon Auth, retraining as a background job |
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

**Login.** The dashboard and the API need an account. Copy `.env.example` to `.env` and
set `AUTH__ADMIN_PASSWORD` (at least 8 characters); the API creates that `admin` user when
it starts. Also set `AUTH__SECRET_KEY` (at least 32 characters) so logins survive an API
restart.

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

### Option C — Neon (cloud database and email sign-up)

The repository is linked to a Neon project (`neon.ts`). `neon deploy` turns on Neon Auth
and writes the connection details to `.env.local`, which git ignores. Two settings in `.env`
use them, and each works without the other:

```bash
# .env
DATABASE__URL=<DATABASE_URL_UNPOOLED from .env.local>   # postgresql://… works as is
AUTH__NEON_AUTH_URL=<NEON_AUTH_BASE_URL from .env.local>
```

```bash
uv run demand-engine db-upgrade && uv run demand-engine publish   # once: tables + latest run on Neon
uv run demand-engine serve --dashboard frontend/dist              # http://127.0.0.1:8000
```

With `AUTH__NEON_AUTH_URL` set, the sign-in card gains a **Create account** tab. Neon Auth
stores the email and password. The API checks Neon's tokens against Neon's public keys and
gives each new account the `analyst` role. An admin can disable those accounts like any
other. Usernames and passwords keep working without the internet, and `make run` /
`demand-engine demo` still use the embedded PostgreSQL.

### API access

Log in at `POST /api/auth/token` (or **Authorize** in http://127.0.0.1:8000/docs) and send
the token as `Authorization: Bearer <token>`. Only `/api/health`, the login and
`/api/auth/config` (is email sign-up on?) are public. With [Neon Auth](#option-c--neon-cloud-database-and-email-sign-up)
on, a token from Neon's SDK works as well.

| Role | Can |
|---|---|
| `analyst` | read every result (items and stores, forecasts with intervals, leaderboard, SHAP, inventory recommendations, simulation studies) and run what-if simulations |
| `admin` | everything an analyst can, plus create users (`POST /api/auth/users`) and retrain |

Retraining runs the whole pipeline in the background and publishes a new run:

```bash
TOKEN=$(curl -s -X POST localhost:8000/api/auth/token -d "username=admin&password=..." | jq -r .access_token)
curl -X POST localhost:8000/api/jobs/retrain -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" -d '{"n_items": 50}'   # 202 + job id (omit n_items for the full run)
curl localhost:8000/api/jobs/1 -H "Authorization: Bearer $TOKEN"    # queued -> running -> succeeded / failed
```

One retraining job runs at a time (409 otherwise); the full default run takes about 13
minutes. More accounts: `POST /api/auth/users` as admin, or
`uv run demand-engine create-user NAME --role analyst`.

The interactive API docs (http://127.0.0.1:8000/docs) list every endpoint with its schema;
the padlock marks those that need a token, and **Authorize** logs in with the same
username and password. Groups: `auth` (login, current user, user management), the result
endpoints (runs, models, series, simulation, explainability, inventory) and `jobs`
(retraining).

![Interactive API docs](docs/screenshots/api_docs.png)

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
