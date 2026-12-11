# Defence demo script (≈ 8 minutes)

## Before the panel arrives (5 min, offline-safe)

```bash
uv run demand-engine demo          # embedded PostgreSQL + API + dashboard on :8000
```

* `.env` must set `AUTH__ADMIN_PASSWORD` (and `AUTH__SECRET_KEY`); the log line "Created
  admin 'admin'" or no "No API users exist" warning confirms a login is possible.
* Open `http://127.0.0.1:8000` (dashboard) and `http://127.0.0.1:8000/docs` (API) in two
  tabs and sign in to both (the form on the front page; **Authorize** in the API docs).
  Signed in, the front page stays at `/about` (**About the project** in the sidebar).
* Open `notebooks/02_results.ipynb` (already executed — no kernel needed to show it).
* Open a terminal in the repo for the live test run.
* **Fallback:** the pipeline results are stored as files in `artifacts/runs/<id>`; the demo
  needs no internet, no Docker and no re-training. If the browser fails, the notebook
  shows every number and chart.

## 1. The problem — 30 s

Tell it on the front page (`/about`): hero, then scroll through *How it works*.

"Retailers must decide every day *how much stock to hold* for thousands of products.
Too little loses sales; too much ties up cash. This project forecasts demand for ~2,000
Walmart SKU-store pairs and turns forecasts into ordering decisions — and proves the
value by simulating 12 weeks of demand the models never saw."

## 2. Overview page — 1 min

* **76.9 % cost saving, fill rate 84 % → 98.6 %** versus a min/max rule of thumb.
* Point at the stacked bars: the rule of thumb loses money on **stock-outs** and on
  **too many small orders**; the optimised policies hold more stock but far fewer orders.
* The trade-off chart: the ML policy is cheaper at every service level.

## 3. Forecast explorer — 1.5 min

* Pick a high-volume item (top of the list). Show actuals, LightGBM forecast, the 80 %
  band and the moving-average baseline after the dashed "test" line.
* Scroll to **"Why this forecast?"** — SHAP: recent sales level, item identity, weekday,
  price. "The model is not a black box: every forecast is decomposed into drivers."
* Filter *Demand type = intermittent* — most retail series are mostly zeros, which is
  why we use a Tweedie loss and Croston/TSB baselines.

## 4. Inventory page — 1.5 min

* Table: forecast per day, **bias adjustment**, σ of lead-time error, safety stock,
  reorder point, EOQ order size — for every SKU-store.
* Click a row: the simulated inventory saw-tooth, reorder point line, purple orders, red
  lost sales. Toggle *Rule of thumb* to show the stock-outs it causes.
* *Replenishment rules*: the same test period under (s, Q), (s, S), (R, S) and newsvendor
  service levels. ML beats the moving average under every rule; continuous review is far
  cheaper than weekly ordering. If asked about the 28-day row's lower fill rate: its 34-day
  protection period exceeds the 28-day forecast window, so the error spread falls back to
  an i.i.d. estimate (a documented limitation).
* Scroll to *Robustness*: 200 replays with suppliers early or late (lead time ~ N(7, 2)
  days), every policy facing the same delays. ML is cheaper in 95.5 % of replays; the few
  red bars are replays where it is not, so the claim is honest about its uncertainty.

## 5. What-if — 1.5 min (the "wow" moment)

* Drag **lead time** from 7 → 14 days: ~2,000 policies are recomputed and 12 weeks
  re-simulated in about half a second; the ML advantage grows (≈ 2.8 %) because longer
  lead times make forecast accuracy matter more.
* *Reset*, then lower the **cost per order** to $2: orders become more frequent, again rewarding
  better forecasts (≈ 3.4 %). Press *Reset*.

## 6. Models page — 1 min

* Seven models, rolling-origin backtesting; champion chosen on **validation**, test shown
  for honesty. LightGBM: WRMSSE 0.833 vs 0.870 for the moving average.
* Global SHAP: the horizon-aware origin features dominate — the design decision that took
  LightGBM from "no better than a moving average" to clearly best.

## 7. Engineering — 1 min

```bash
uv run pytest -q -m "not integration"   # fast unit tests, a few seconds
uv run pytest -q                          # all 370+ tests incl. real PostgreSQL, ~2 min
```

* `mypy --strict`, ruff, 98 % coverage, GitHub Actions, Docker Compose, Alembic migrations.
* Security: JWT login with `admin` / `analyst` roles; retraining is an admin-only
  background job (`POST /api/jobs/retrain`, polled at `GET /api/jobs/{id}`).
* Highlight two tests: the **leakage test** (future values randomised → features unchanged)
  and the **what-if consistency test** (API re-simulation reproduces the pipeline exactly).

## Likely questions — short answers

| Question | Answer |
|---|---|
| Why is the ML gain only ≈ 1.3 % at 95 %? | Lot sizes are large (EOQ ≈ weeks of cover), so most cost is structural; forecasts change *when* to reorder. The gain grows with lead time, lower service targets and cheaper ordering — the what-if page shows it. Daily accuracy (4 % better WRMSSE) only partly transfers to 7-day cumulative error (8 % lower σ). |
| How do you know there is no leakage? | Lags ≥ horizon, origin features read only data at `t − h`, a test randomises all future targets and asserts identical features; policies may only use forecasts issued before each simulated day. |
| What went wrong during the project? | (1) A static baseline reorder point averaged forecasts from *future* windows — look-ahead bias that flattered the baseline. (2) A zero 28-day forecast collapsed EOQ to 1 unit, flattering ML. Both fixed; the comparison is now strictly like-for-like. |
| Why not deep learning? | M5 winners were LightGBM ensembles; on a laptop-sized subset trees train in ~90 s per fit, explain exactly (TreeSHAP) and need no GPU. |
| Is the safety stock formula valid for intermittent demand? | It assumes roughly normal cumulative errors; cumulating over the lead time helps, and the bias term corrects systematic error. An empirical-quantile buffer is the natural extension (see limitations). |
| What if supplier lead times vary? | The Monte Carlo study replays the test period 200 times with lead times ~ N(7, 2) days; every policy sees the same draws in a replication. ML is cheaper in 95.5 % of replications (mean 1.6 %). Both studies, and the (s, S), (R, S) and newsvendor variants, are on the Inventory page and in `inventory_report.md`. |
| How would this go to production? | Schedule `run-all` weekly (or an admin calls `POST /api/jobs/retrain`, which runs it as a background job), publish to Postgres (already transactional + pruning), serve via the containers; MLflow tracks every run. |
| How is the API secured? | JWT bearer tokens (HS256, 60 min) from `POST /api/auth/token`; passwords hashed with scrypt; two roles — analysts read and simulate, admins also manage users and retrain. The account is re-checked on every request, so a disabled user is locked out at once. Integration tests cover 401/403 for every role. Optionally, people sign up with an email through Neon Auth (managed Better Auth); the API verifies Neon's EdDSA tokens against Neon's public keys and makes them analysts. |
