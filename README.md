# Celeris demand forecasting and planning

[![Celeris v2: orders are not demand; history and the planning forecast](docs/img/banner.png)](docs/dashboard_guide.md)

**v2:** local improvement branch; no v2 deployment.<br>
UI overhaul complete: all 14 pages reviewed at 1440px and 960px; [verification and memory checks](docs/dashboard_guide.md#ui-verification-29-nov-2026).<br>
**Submitted v1 dashboard:** [demand-forecast-planning.streamlit.app](https://demand-forecast-planning.streamlit.app)<br>
**Submitted v1 demo video:** [youtu.be/VxaquCx3BBQ](https://youtu.be/VxaquCx3BBQ)<br>
**Docs:** [Dashboard guide](docs/dashboard_guide.md) · [Final forecast (submission.csv)](outputs/submissions/submission.csv)

Forecast of **unconstrained monthly demand** for 3,068 SKU × region series (Nov 2026 → May 2028), built from a messy
ERP extract, plus a 14-page planning dashboard. MKS AI/ML Hackathon, Phase 2 (solo entry).

| | |
|---|---|
| **Final forecast** | `outputs/submissions/submission.csv` (58,219 rows, `Date,SKU_ID,Region,Units_Sold_Forecast`) |
| **Accuracy (rolling-origin backtest, 19-month horizon)** | **v1 submitted: WAPE 27.20%, bias −3.83%; v2: WAPE 27.18%, bias −3.48%**. Seasonal naive 38.3%; accuracy is unchanged in practice. |
| **Business impact (v2)** | about 182k fewer units of forecast error a year than repeating last year's orders; 242 series flagged for a planner, with 47.5k units at stake (a review priority, not avoidable loss) |
| **Close to the limit** | a hindsight yardstick misses by 26.6%; on the same monthly-buyer rows, v1 misses by 27.1% and v2 by 27.0%. Knowing each series' total would cut v2 WAPE only from 27.2% to 24.2%. |
| **Ranges** | P10/P50/P90 per row: held-out P10–P90 coverage v1 86.0%, v2 86.2% (nominal 80%, so slightly conservative) |
| **Dashboard** | Streamlit, the same 14 pages: 5 required views, all 7 optional views, a four-chapter evidence story and a page walking one series through the method |

The seven provided competition CSVs are preserved byte-for-byte in `data/raw/` in this private v2 repository.

**Contents:** [Key findings](#key-findings) · [1. Quick start](#1-quick-start) ·
[2. Data](#2-what-is-in-the-data-and-what-i-did-about-it) · [3. Model](#3-model-de-lump--forecast-latent-demand--re-render) ·
[4. Validation](#4-validation) · [5. Dashboard](#5-dashboard) ·
[6. Architecture](#6-architecture-and-how-to-change-things) · [7. Use of AI tools](#7-use-of-ai-tools)

## Key findings

The dashboard groups the evidence into four chapters. Each finding says what happens, why it matters,
and what to do; technical detail sits in a Method box. Evidence is computed from the pipeline outputs.

1. **Orders are not demand.** A quarter of series order in lumps; each order covers the months since the
   previous one. Stockouts hid 34% of requests in recorded shortage months (82k units), but isolated
   episodes show no lasting demand loss beyond the lost units. Use requests, restore order cycles, and
   value safety stock by units lost. Before the 9% January 2023 increase, Tier-1 Distributor and
   Aftermarket December orders were 1.42× and 1.44× their normal December; January was 0.68× and 0.70×.
   Direct OEM and Export did not pre-buy. This happened once: plan a timing shift only for a large increase.
2. **Customers change suddenly.** The 16 lost accounts stopped at full volume. After two missed months,
   13 of 44 monthly buyers never returned; after three, 13 of 15. Call after the second miss, months before
   the model drops an account after nine months without an order (or four missed expected orders).
   The Nexon Europe strike lost 1.56 months of demand; only 0.31 months came back in the next six, within
   normal noise. Helios India's added capacity lifted orders 33% immediately and averaged 1.26× since.
   Each rests on one event: plan shutdowns without catch-up and re-baseline added capacity at once.
   Successors are new products: 5 of 6 change technology; only 4 of 25 predecessor series keep the same
   customer and region. Plan their launch rather than copying the predecessor's volume or mix.
3. **The calendar and the market.** Regional shutdowns include moving Lunar New Year and Ramadan.
   Asia Pacific October and India monsoon/festive months reveal seasons the current model misses; review
   those months. EV parts rise 16% and ICE parts fall 6% in forecast monthly demand against the last year;
   growth slows as the given EV adoption index levels off. Other macro links reverse in 17 of 56 pairs,
   and only 13 keep their lead time: use them for scenario ranges, not point forecasts.
4. **What is left.** A typical month is 23% off its usual level; the next-month correlation is +0.02.
   Knowing each series' true total would cut v2 WAPE from 27.2% to 24.2%, and available history does not
   predict which series will run high. Use P10–P90 ranges and review exceptions rather than chasing noise.

Two accounting findings sit where a planner needs them: **Data health** shows all 380 unrecoverable
ERP rows in Latin America Aftermarket and Export, March–May 2023 (missing, never zero). **Stockouts &
lost sales** shows 13.3k backordered units counted twice, 0.11% of reconstructed demand; correcting this
is a later model item. The current forecast and backtest retain the same truth definition.

---

## 1. Quick start

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Windows (Linux/macOS: .venv/bin/pip); Python 3.12
.venv/Scripts/pip install -e .

# data/raw/ already contains the seven provided competition CSVs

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
   permanent breaks (e.g. Helios India second line). v2 adds a market-entry ramp for young MEA history.
5. **Lifecycle & events**: learned launch ramp (35% of mature level in months 0–2, mature after ~9),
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
* **v2 tuning protocol:** five origins (2022-10, 2023-04, 2023-10, 2024-04, 2024-10), capped at 2025-10.
  The 2025-10 origin was locked and scored once after tuning: v1 WAPE 25.78%, v2 25.80%. No accuracy gain
  is claimed. Full experiment history: [v2 model log](reports/v2_model_log.md).
* The ensemble weight was also chosen leave-one-origin-out: v1 WAPE 27.27%; v2 27.26% (v2 weights 0.15–0.35).
* **Bias:** v1 −3.83%, v2 −3.48%. The early origins account for the under-forecast; the entry ramp
  reduces MEA's 2022-origin bias from −34.5% to −31.3%. It corrects young-market history, with little
  effect on the mature market at the real forecast date.
* **Intervals** are checked out of sample: fitted on the 2022–24 origins and scored on 2025; v1 coverage
  86.0%, v2 86.2%. P10–P90 is nominally an 80% range, so this is slightly conservative.
* **Pre-buying (v1 development, retained in v2)**, compared in tagged backtest experiments: the earlier model
  scaled pre-buying with every price increase. That slope, fitted on 2–5 % increases, put January and
  February 2023 about 20 % too low in the structural model at the 2022 origin, and deepened later Januaries
  that had no swing. Pre-buying only from 6 % up gives the same WAPE (27.20 % against 27.19 %), a smaller
  bias (−3.8 % against −4.0 %; winter months −5.4 % against −6.1 %) and a normal fitted season. Switching
  pre-buying off entirely scores the same too, but would leave the price what-if without a learned effect.
  LightGBM keeps every increase as a feature: its trees learn that only the large one moved orders.
  December 2022 itself stays under-forecast by about 23 %: nothing before October 2022 showed pre-buying.

| Model | v1 (submitted) WAPE | v2 WAPE |
|---|---|---|
| Ensemble (final) | **27.20%** | **27.18%** |
| Structural alone | 27.42% | 27.36% |
| Global LightGBM alone | 28.61% | 28.61% |
| Seasonal naive | 38.25% | 38.25% |
| TSB / SBA / Croston | 50.9 / 50.8 / 51.0% | 50.9 / 50.8 / 51.0% |
| 12-month mean | 50.8% | 50.8% |

How close to the floor: a typical month is 23 % off its usual level at random (white noise, no carry-over
to the next month). On monthly buyers, a hindsight yardstick (the median of the six months either side of
each month) has a WAPE of 26.6%; on the same backtest rows v1 scores 27.1% and v2 27.0%. (The 27.2% above covers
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
| Start here | Executive overview · What the data hides |
| Read the history | Data health · Demand explorer · Anomaly monitor · Stockouts & lost sales · Macro drivers & EV shift |
| Check the forecast | How the forecast works · Forecast & accuracy · Launches & end-of-life · What-if scenarios |
| Make a plan | Procurement plan · Planner exceptions · Data download |

The five required views are Executive overview, Data health, Demand explorer, Anomaly monitor and
Forecast & accuracy; all seven optional views from the brief are there too, plus *What the data hides* and
*How the forecast works*.

* **What the data hides** combines the original and v2 findings into ten sections in four chapters:
  *Orders are not demand*, *Customers change suddenly*, *The calendar and the market*, *What is left*.
  Each gives what happens, why it matters, what to do, chart evidence and an *In the forecast* line.
* **Executive overview** notes, computed for the current filter: what the data hides (lumpy ordering,
  unshipped demand, sudden account losses, the shutdown calendar) and what it means for the next 19 months (error avoided against
  the naive benchmark, the EV shift, the Orion retooling, the planner review list), each linked to its
  evidence.
* **How the forecast works** follows one series through the method: recorded orders, the monthly demand
  behind them and its forecast, and the forecast turned back into orders with P10–P90, next to that
  series' own backtest error.
* **Data health** shows one series as delivered next to its clean version, the ERP missing-row incident,
  then one real raw record per kind of error. The *Anomaly monitor* explains errors versus real events.
  *Stockouts & lost sales* shows losses by cause and family and the backorder double count.
* **What-if** reports indicator shocks (e.g. PMI −3) as a range: the sensitivities estimated on 2019–22
  and on 2023–26 disagree (the first half is dominated by the 2020–21 swing), so both are shown. Links with
  the wrong economic sign (demand rising as PMI falls) count as no effect. The EV index and price scenarios
  use the forecast model's own fitted effects.
* History and forecast share one timeline; the forecast window is hatched (the drafting convention for
  a projection) on every chart that reaches into it. In charts, blue is the forecast, graphite and grey
  are history, amber marks something to act on or that was wrong (exceptions, overdue orders, corrected
  raw values), olive is a what-if scenario, and peach tints a highlighted period. Product families keep one
  fixed colour from a colour-blind-safe palette. Method details (formulas, test scores)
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
               discoveries.py, customers.py (story evidence), cleaning_examples.py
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

This is a solo entry. I used AI coding assistants (Claude Code and, for v2, OpenAI Codex) as tools under my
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
