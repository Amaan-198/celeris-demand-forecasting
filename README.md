# Celeris demand forecasting and planning

> **Orders are not demand.** Forecast the monthly demand behind the orders, and the error falls from 38% (repeating
> last year) to **27%**, within half a point of a hindsight yardstick that is allowed to see the future.

**▶ [Demo video](https://youtu.be/VxaquCx3BBQ)** · **[Live dashboard](https://demand-forecast-planning.streamlit.app)**
(no install; may take a minute to wake up) · [Dashboard guide](docs/dashboard_guide.md) ·
[Final forecast](outputs/submissions/submission.csv)

[![One quarterly customer: the orders as recorded, the steady monthly demand behind them and its forecast, and the forecast turned back into orders with P10–P90 ranges](docs/img/hero_method.png)](https://demand-forecast-planning.streamlit.app/forecast_method)
<sub>One quarterly customer: (1) the orders as recorded, (2) the steady monthly demand behind them and its forecast, (3) the forecast turned back into orders, with P10–P90 ranges.</sub>

Forecast of **unconstrained monthly demand** for 3,068 SKU × region series (Nov 2026 → May 2028), built from a messy
ERP extract, plus a 14-page planning dashboard. MKS AI/ML Hackathon, Phase 2 (solo entry).

| | |
|---|---|
| **Final forecast** | `outputs/submissions/submission.csv` (58,219 rows, `Date,SKU_ID,Region,Units_Sold_Forecast`) |
| **Accuracy (rolling-origin backtest, 19-month horizon)** | **WAPE 27.2 %**, bias −3.8 % · seasonal naive 38.3 % · 12-month mean 50.8 % · Croston/SBA/TSB ≈ 51 % |
| **Business impact** | about 181k fewer units of forecast error a year than repeating last year's orders; lost accounts, launches, end-of-life and customer events handled explicitly; 242 series flagged for a planner |
| **Close to the limit** | a hindsight yardstick that sees six months either side of each month misses by 26.6 %; the forecast, made 1–19 months ahead, misses by 27.1 % on the same rows |
| **Ranges** | P10/P50/P90 per row: 86 % of actuals inside P10–P90 on a held-out origin (nominal 80 %, so slightly conservative) |
| **Dashboard** | Streamlit, 14 pages: 5 required views, all 7 optional views, a page with the seven patterns found in the data and their evidence, and a page that walks one series through the method |

![History and the 19-month forecast with its P10–P90 range](docs/img/hero.png)

The competition data is not in the repository: put the six CSV files in `data/raw/` (see Quick start).

**Contents:** [Key findings](#key-findings) · [1. Quick start](#1-quick-start) ·
[2. Data](#2-what-is-in-the-data-and-what-i-did-about-it) · [3. Model](#3-model-de-lump--forecast-latent-demand--re-render) ·
[4. Validation](#4-validation) · [5. Dashboard](#5-dashboard) ·
[6. Architecture](#6-architecture-and-how-to-change-things) · [7. Use of AI tools](#7-use-of-ai-tools)

## Key findings

Each one has a chart with the evidence on the dashboard page *What the data hides*.

1. **Orders are not demand.** A quarter of the series order every 2nd month, quarterly or 2 months in 3, at
   fixed points in the calendar, and an order carries the demand of every month since the previous one:
   orders placed 1, 2 and 3 months after the last are a median 1.0, 1.8 and 2.9 months' worth. Forecasting
   the monthly demand behind the orders and re-collecting it into order months is the core of the method:
   error falls from 38 % (repeat last year) and 51 % (smoothing methods) to 27 %.
2. **Every region has its own shutdown calendar, and two move every year.** Europe drops to about half its
   usual demand in August and North America to about 0.6× in July; Asia Pacific follows Lunar New Year
   (January or February) and Middle East & Africa follows Ramadan, about 11 days earlier each year; Latin
   America slows every December, which the events calendar does not list. The forecast places each dip
   in its month of 2027–28.
3. **Stockouts hid 34 % of the demand in shortage months** (82k units, mostly the 2021–22 semiconductor
   allocation), and the stockout file misses some: 46 more months show the shortfall-and-catch-up
   signature. The forecast learns from requests, not shipments.
4. **Customers pre-bought only once:** before the 9 % increase of January 2023 (announced in November),
   December rose to 1.06× the autumn level and January fell to 0.74×; increases of 2–5 % (including the same
   4.5 % in 2024) left no visible swing. The model therefore pre-buys only for increases of at least 6 % (any
   threshold between 5 % and 9 % fits the history equally), so the 4.5 % of 2027 and 4.0 % of 2028 get a
   normal winter. This replaced a pre-buy proportional to every increase: same accuracy, smaller winter bias
   (see Validation).
5. **EV parts +16 %, ICE parts −6 %** in monthly demand over the forecast window against the last 12
   months; demand follows the EV adoption index (+5.0 % per point for EV parts), and the index levels off,
   so EV growth slows instead of compounding.
6. **Macro indicators do not lead demand reliably:** between 2019–22 and 2023–26, 17 of 56 family ×
   indicator links reverse direction and only 13 keep their lead, so indicators drive what-if ranges, not
   the point forecast.
7. **What remains is noise:** a typical month is 23 % off its usual level, and that deviation says nothing
   about the next month (correlation +0.02). A hindsight yardstick (each monthly buyer's month set to the
   median of the six months either side) misses by 26.6 % (WAPE); on the same backtest rows the forecast,
   made 1–19 months ahead, misses by 27.1 %.

---

## 1. Quick start

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Windows (Linux/macOS: .venv/bin/pip); Python 3.12
.venv/Scripts/pip install -e .

# put the competition files in data/raw/ (train.csv, test.csv, macro_indicators.csv,
# sku_master.csv, events_calendar.csv, inventory_stockouts.csv)

.venv/Scripts/python -m celeris.pipeline          # all stages, ~10 min on a laptop
.venv/Scripts/python -m pytest -q                 # tests (dashboard pages too, once outputs exist)
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .   # lint and format
.venv/Scripts/streamlit run dashboard/app.py      # dashboard at http://localhost:8501
```

Stages can be run on their own: `python -m celeris.pipeline clean panel anomalies insights backtest forecast`.

| Stage | Output |
|---|---|
| `clean` | `data/processed/*.parquet`, `reports/data_quality.json` (machine-readable data-quality report) |
| `panel` | `data/interim/panel.parquet`: complete series × month grid, ordering cycles |
| `anomalies` | `outputs/anomalies/anomaly_register.csv`, de-lumped latent demand |
| `insights` | `outputs/insights/`: feature table, intermittency classes, macro lead/lag, stability, EV shift, what-if sensitivities per period |
| `backtest` | `outputs/backtest/rows.parquet`, `metrics.json`: all models, 4 origins × up to 19 months |
| `forecast` | submission, `outputs/forecasts/forecast_detailed.csv` (P10/P50/P90, revenue, flags, monthly demand before re-rendering), `model_card.json` |

## 2. What is in the data (and what I did about it)

**Errors (fixed):** dates in 7 formats and a `2062` typo; 3,682 reloaded rows (latest load wins);
~30 region spellings, SKU/customer/channel variants and customer-name typos; units with commas,
placeholders, sign errors and ×10 errors; prices in cents / wrong currency; revenue that does not
reconcile; macro values stored on the wrong scale. Every fix is counted in `reports/data_quality.json`
and every affected row is flagged in the anomaly register.

**Real events (modelled, not "cleaned away"):** the key to this data set is that *orders are not
demand*:

* **Ordering cycles.** Customers order monthly, every 2nd month, quarterly or 2-of-3 months, phase-locked
  to the calendar, and switch cycles over time. A quarterly order is three months of demand in one lump.
  The cycle is detected per series with a 9-state Viterbi pass.
* **Holidays and shutdowns:** Lunar New Year and Ramadan (moving), NA July retooling, EU August.
* **Pre-buying** before a 1-January price increase, seen only once: before the 9 % increase of 2023 (announced
  in November); the 2–5 % increases left no swing.
* **Stockouts:** shipments understate demand; requested units are the truth (the file is incomplete:
  suspected unlisted months are flagged).
* **Lifecycle:** launch ramp-ups, phase-outs before EOL, successors via `Replaces_SKU`.
* **Accounts:** lost accounts, customer switches, a strike, a capacity expansion, a new region (MEA).

## 3. Model: "de-lump → forecast latent demand → re-render"

1. **Order calendar** per series: cycle and phase, shutdown months, lost accounts.
2. **De-lumping**: every order is spread over the months it covers → latent monthly demand.
   Holiday months carry less weight (learned effect), shutdown months a learned carry-over.
3. **Drivers** on latent demand: month-of-year season, pre-buy (only for increases of at least 6 %; see below),
   EV adoption (EV parts +5.0 % per index point, ICE −1.1 %), learned regional holiday effects
   (LNY −0.79, Ramadan −0.32, NA July −0.19, EU August −0.46 log per month, +0.1 catch-up).
4. **Level** per series: recency-weighted (half-life 12 months), one-off orders capped, re-estimated after
   permanent breaks (e.g. Helios India second line).
5. **Lifecycle & events**: learned launch ramp (≈40 % of mature level in months 0–2, mature after ~9),
   learned EOL fade (constrained to fall towards EOL), zero after EOL; launches without history get the
   regional prior; customer events in the window (Orion NA retooling 2027-07/08) get a factor learned from
   past events (≈0.14×).
6. **Re-render**: latent demand is turned back into orders with each series' calendar.
7. **Ensemble** with a global LightGBM model (direct multi-horizon, trained only on pseudo-origins before
   each backtest origin): 0.7 × structural + 0.3 × LightGBM.
8. **P10/P50/P90** from backtest error quantiles by forecast size; aggregate ranges come from the backtest
   errors of the same aggregate (row quantiles do not add up). Point forecasts are bottom-up, so every
   level of the hierarchy adds up.

## 4. Validation

* **Rolling origin**: origins 2022-10, 2023-10, 2024-10, 2025-10 (October like the real origin),
  horizon 19 months (the 2025 origin has 12 months of actuals so far), only information available at the
  origin. Ordering cycles are **re-estimated inside each fold** (I found and fixed a leak: Viterbi is a
  smoother and looked ahead).
* **Scored against unconstrained demand** (requested units where a stockout is listed).
* **WAPE** (Σ|y−ŷ| / Σy) and **bias** (Σ(ŷ−y) / Σy), by family, region and horizon in the dashboard.
* The ensemble weight was also chosen leave-one-origin-out (weights 0.2–0.35, WAPE 27.3 %).
* **Where the −3.8 % bias comes from:** the 2022 and 2023 origins (−5.8 % and −8.8 %); the 2024 and 2025
  origins are within ±1.5 %. Middle East & Africa, entered in 2022 and still ramping up at the early
  origins, accounts for over a third of the shortfall (bias −34 % from the 2022 origin, −1 % from 2025).
* **Intervals** are checked out of sample: fitted on the 2022–24 origins and scored on 2025, 86 % of actuals
  fall inside P10–P90 (8 % below P10, 6 % above P90).
* **Pre-buying** (compared in tagged backtest experiments): the earlier model
  scaled pre-buying with every price increase. That slope, fitted on 2–5 % increases, put January and
  February 2023 about 20 % too low in the structural model at the 2022 origin, and deepened later Januaries
  that had no swing. Pre-buying only from 6 % up gives the same WAPE (27.20 % against 27.19 %), a smaller
  bias (−3.8 % against −4.0 %; winter months −5.4 % against −6.1 %) and a normal fitted season. Switching
  pre-buying off entirely scores the same too, but would leave the price what-if without a learned effect.
  LightGBM keeps every increase as a feature: its trees learn that only the large one moved orders.
  December 2022 itself stays under-forecast by about 23 %: nothing before October 2022 showed pre-buying.

| Model | WAPE |
|---|---|
| Ensemble (final) | **27.2 %** |
| Structural alone | 27.4 % |
| Global LightGBM alone | 28.6 % |
| Seasonal naive | 38.3 % |
| TSB / SBA / Croston | 50.9 / 50.8 / 51.0 % |
| 12-month mean | 50.8 % |

How close to the floor: a typical month is 23 % off its usual level at random (white noise, no carry-over
to the next month). On monthly buyers, a hindsight yardstick (the median of the six months either side of
each month) has a WAPE of 26.6 %; the forecast, on the same backtest rows, 27.1 %. (The 27.2 % above covers
every series, zeros included, so it is not the like-for-like number.)

**Things I tried that did not work (measured):** per-SKU trend lines (WAPE 36–37 %), SKU-pooled shrunk
trends (≥27.6 %), region × month seasonality (27.6 %), stepwise macro regressions per family (unstable),
and even a *perfect* (oracle) family-level macro index gave no gain. Lead/lag analysis shows why: the best
lead (0–6 months) is the same in 2019–22 and 2023–26 for only 13 of 56 family × indicator pairs, little more
than chance, and 17 pairs reverse direction. Macro indicators are therefore used for insight and what-if
scenarios, not in the point forecast.

## 5. Dashboard

One Streamlit app with a top menu in four groups and one row of shared, cascading filters
(family → SKU → region → channel → customer):

| Group | Pages |
|---|---|
| Overview | Executive overview · What the data hides |
| History | Data health · Demand explorer · Anomaly monitor · Stockouts & lost sales · Macro drivers & EV shift |
| Forecast | How the forecast works · Forecast & accuracy · Launches & end-of-life · What-if scenarios |
| Planning | Procurement plan · Planner exceptions · Data download |

The five required views are Executive overview, Data health, Demand explorer, Anomaly monitor and
Forecast & accuracy; all seven optional views from the brief are there too, plus *What the data hides* and
*How the forecast works*.

* **What the data hides** tells the story of the history in seven sections: each states a pattern found in
  the data, proves it with one chart (measured so that it does not depend on the model it motivates) and
  says what it changed in the forecast.
* **Executive overview** notes, computed for the current filter: what the data hides (lumpy ordering,
  the shutdown calendar, unshipped demand) and what it means for the next 19 months (error avoided against
  the naive benchmark, the EV shift, the Orion retooling, the planner review list), each linked to its
  evidence.
* **How the forecast works** follows one series through the method: recorded orders, the monthly demand
  behind them and its forecast, and the forecast turned back into orders with P10–P90, next to that
  series' own backtest error.
* **Data health** shows one series as delivered next to its clean version, then one real raw record per
  kind of error; the *Anomaly monitor* explains how each kind of real event was told apart from an error.
* **What-if** reports indicator shocks (e.g. PMI −3) as a range: the sensitivities estimated on 2019–22
  and on 2023–26 disagree (the first half is dominated by the 2020–21 swing), so both are shown. Links with
  the wrong economic sign (demand rising as PMI falls) count as no effect. The EV index and price scenarios
  use the forecast model's own fitted effects.
* History and forecast share one timeline; the forecast window is hatched (the drafting convention for
  a projection) on every chart that reaches into it. In charts, blue is the forecast, graphite and grey
  are history, amber marks something to act on or that was wrong (exceptions, overdue orders, corrected
  raw values), and violet is a what-if scenario; product families keep one fixed colour from a colour-blind-safe palette. Method details (formulas, test scores)
  sit in a collapsed *Method* box under the chart they explain.
* Every number is read from the pipeline outputs; nothing is typed in by hand.

**[Dashboard guide](docs/dashboard_guide.md)**: every page and chart with a screenshot, how to read it,
where its numbers come from, and which requirement it covers.

## 6. Architecture and how to change things

```
configs/default.toml        every tunable setting (backtest, structural, drivers, LightGBM, ensemble, intervals)
src/celeris/
  settings.py               loads the TOML; --set key=value overrides; snapshot saved with every experiment
  artifacts.py              one registry of every file read or written (used by pipeline and dashboard)
  context.py                reference data (SKU master, events, macro) passed to models
  data/        clean.py, panel.py                       raw extract -> clean rows -> series x month grid
  features/    drivers.py, holidays.py, customer_events.py
  models/      base.py (Forecaster interface), structural.py, ml.py, baselines.py, ensemble.py, registry.py
  evaluation/  backtest.py, intervals.py, experiments.py
  analysis/    anomalies.py, insights.py, findings.py (key findings for any selection),
               discoveries.py (evidence for "What the data hides"), cleaning_examples.py
  planning/    window.py, exceptions.py, procurement.py, scenarios.py   (logic behind the planning pages)
  reporting.py              submission validation, detailed forecast, revenue, model card
  pipeline.py               stages with declared inputs/outputs; status; leaderboard
dashboard/     app.py, menu.py (page registry), data.py (loads artifacts by name), charts.py, theme.py, ui.py,
               views/*.py (rendering only; logic lives in the package)
docs/          dashboard_guide.md (+ img/, regenerated by screenshots.py)
tests/         parsers, cycles, rendering, holidays, events, settings, ensemble, submission contract,
               planning logic, every dashboard page through the real navigation
```

Every model implements one interface (`models/base.py`): `fit(history, context)`, `predict(keys)`, and
optionally `info()` (fitted effects for the model card) and `knowledge_mask(keys)` (rows that used
known-future information). The backtest, the ensemble and the final forecast only use that interface.

| I want to... | Do this |
|---|---|
| try a different setting | `python -m celeris.pipeline backtest --models structural --set structural.half_life=10 --tag hl10` |
| compare experiments | `python -m celeris.pipeline leaderboard` (every tagged run is in `outputs/experiments/`) |
| make a setting the default | edit `configs/default.toml`, then `python -m celeris.pipeline backtest forecast` |
| add a model | write a `Forecaster` subclass, add one line to `models/registry.py`, backtest it with `--models name` |
| change the ensemble | `[ensemble] members` / `weights` in the config |
| use another data drop | point `[paths] raw` at the folder, then run the whole pipeline |
| see what needs re-running | `python -m celeris.pipeline status` (missing / stale artifacts) |

The forecast stage refuses to write a submission that breaks the contract (row count, keys and order
of `test.csv`, non-negative integers).

## 7. Use of AI tools

This is a solo entry. I used an AI coding assistant (Anthropic's Claude, via Claude Code) as a tool under my
close supervision: I set every task, reviewed every change before keeping it, and made every final decision.

**What I decided and did myself**

* **The approach:** reading the data as orders rather than demand, the "de-lump → forecast latent demand →
  re-render" method, WAPE as the target metric, and the rolling-origin validation design.
* **Every modelling call:** which ideas to test, which to keep and which to drop. Each was judged on the
  backtest numbers, not on the assistant's opinion (the dead ends are listed in section 4).
* **Testing and checking:** I ran the pipeline, backtests and test suite, inspected the outputs and
  questioned results that looked wrong. One example is the look-ahead leak in the ordering-cycle detection
  (section 4), which was found, fixed and re-scored this way.
* **The dashboard:** what each page should show and say. I reviewed every page in the browser and sent
  back anything that looked wrong, down to alignment and wording.

**What the assistant did, on my instructions**

* Wrote and refactored code (pipeline, tests, dashboard) to my specification, and ran the exploratory
  analyses and experiments I asked for.
* Applied frontend-design guidance to the visual system I chose. I also used a separate AI review of the
  pages as a checklist, and decided myself which of its points to act on.
* Drafted documentation (this README and the dashboard guide), which I edited and approved.

I understand every part of this repository and can explain and defend each module and result. No
external data was used.
