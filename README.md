# Celeris demand forecasting and planning

[![Celeris v2: orders are not demand; history and the planning forecast](docs/img/banner.png)](docs/dashboard_guide.md)

**This version (v2):** improved model, findings and dashboard; the dashboard runs locally ([Quick start](#1-quick-start)).<br>
**Earlier version (v1), still online:** [dashboard](https://demand-forecast-planning.streamlit.app) ·
[demo video](https://youtu.be/VxaquCx3BBQ)<br>
**Docs:** [Dashboard guide](docs/dashboard_guide.md) · [Final forecast (submission.csv)](outputs/submissions/submission.csv)

Forecast of **unconstrained monthly demand** for 3,068 SKU × region series (Nov 2026 → May 2028), built from a messy
ERP extract, plus a 14-page planning dashboard. MKS AI/ML Hackathon, Phase 2 (solo entry).

| | |
|---|---|
| **Final forecast** | `outputs/submissions/submission.csv` (58,219 rows, `Date,SKU_ID,Region,Units_Sold_Forecast`): **2,735,620 units** (2.74M) for Nov 2026 – May 2028, +1.7% on the previous 19 months; likely range 2.59M–3.05M (P10–P90) |
| **Accuracy (rolling-origin backtest, 19-month horizon)** | **v1 submitted: WAPE 27.20%, bias −3.83%; v2: WAPE 27.18%, bias −3.48%**. Seasonal naive 38.3%; accuracy is unchanged in practice. |
| **Business impact (v2)** | about 182k fewer units of forecast error a year than repeating last year's orders; 242 of 3,068 SKU-region pairs flagged for a planner, with 48k units at stake (a review priority, not avoidable loss) |
| **Close to the limit** | a hindsight yardstick misses by 26.6%; on the same monthly-buyer rows, v1 misses by 27.1% and v2 by 27.0%. Knowing in advance how much each SKU would sell in each region would cut v2 WAPE only from 27.2% to 24.2%. |
| **Ranges** | P10/P50/P90 per row: held-out P10–P90 coverage v1 86.0%, v2 86.2% (nominal 80%, so slightly conservative) |
| **Dashboard** | Streamlit, 14 pages: 5 required views, all 7 optional views, *What the data hides* (ten findings in four chapters) and a page walking one SKU in one region through the method |

The seven provided competition CSVs are included byte-for-byte in `data/raw/` (they match the official SHA-256
checksums), so the pipeline runs from a fresh copy without any other download.

**Contents:** [Key findings](#key-findings) · [1. Quick start](#1-quick-start) ·
[2. Data](#2-what-is-in-the-data-and-what-i-did-about-it) · [3. Model](#3-model-de-lump--forecast-latent-demand--re-render) ·
[4. Validation](#4-validation) · [5. Dashboard](#5-dashboard) ·
[6. Architecture](#6-architecture-and-how-to-change-things) · [7. Use of AI tools](#7-use-of-ai-tools)

## Key findings

The dashboard page *What the data hides* presents ten findings in four chapters. Each says what happens,
why it matters and what to do, with chart evidence and an *In the forecast* line; technical detail sits
in a Method box. Every number is computed from the pipeline outputs.

**Orders are not demand**

1. **Orders arrive in lumps; the demand behind them is steady.** 25% of SKU-region pairs order every
   second month, quarterly or two months in three, at fixed points in the calendar; each order carries the
   demand of every month since the last one. Forecasting that steady demand and placing it back in each
   customer's order months cuts error from 38% (repeating last year) and 51% (smoothing methods) to 27%.
2. **Stockouts hid 34% of what customers asked for; no lasting demand drop is visible.** 82k units were
   requested but never shipped, mostly in the Electrical Assemblies semiconductor allocation, and 46 more
   months show a stockout that the stockout file does not list. Isolated stockouts leave no lasting drop
   against months without a stockout. The model learns from requested units.
3. **Before a large price increase, Aftermarket and Tier-1 Distributor buy early in December.** Before the
   9% increase of January 2023 they ordered 1.44× and 1.42× a normal December, then 0.70× and 0.68× a normal
   January; Direct OEM and Export did not, and 2–5% increases left no swing. It is a timing shift, so the
   forecast applies pre-buying only from a 6% increase (none in the window).

**Customers change suddenly**

4. **Accounts are lost suddenly, at full volume; two missed months are the warning.** The 16 lost accounts
   ordered 1.02× their previous year's level in their last year. A monthly buyer that misses two months in
   a row never returns in 13 of 44 cases; after three, in 13 of 15. Call after the second miss, months
   before the model's own rule (nine months without an order, or four missed expected orders) drops it.
5. **A customer's shutdown is demand lost, and its new capacity is demand gained at once.** The Nexon
   Europe strike lost 1.6 months of demand and only 0.3 of a month came back, within normal noise; Helios
   India's second line lifted orders 33% in the first month (1.26× on average since). Plan the Orion
   retooling (Jul–Aug 2027) without catch-up; re-baseline added capacity at once.
6. **A replacement part is a new product, not a relabelled old one.** 5 of 6 successors changed technology;
   only 4 of 25 predecessor SKU-region pairs kept the same customer and region; old and new together sold
   0.75–2.32× the old part's volume a year after launch. Launches start from the regional launch level.

**The calendar and the market**

7. **Every region has its own calendar; two holidays move every year and some seasons are not in the events
   calendar.** Europe drops to 0.5× a normal month every August and North America to 0.6× every July; Lunar
   New Year and Ramadan move. Latin America slows to 0.7× every December and further regional seasons (for
   example Asia Pacific October) are not listed in the events calendar: plan those months from the region's
   own history.
8. **EV parts grow with EV adoption, and adoption levels off in the forecast window.** EV parts +5.0% and
   ICE parts −1.1% per point of the EV adoption index, so the forecast has EV parts +16% and ICE parts −6% in
   monthly demand against the last 12 months, not a continuing climb. Per-SKU trend lines scored 36–37%.
9. **Economic indicators do not lead demand reliably: 17 of 56 links reverse direction.** Measured in
   2019–2022 and again in 2023–2026, only 13 links keep their lead time. Indicators drive the what-if ranges,
   not the point forecast; even a perfect family-level index did not reduce backtest error.

**What is left**

10. **What remains is noise: no forecast can know a single month.** A typical month is 23% off its usual
    level, and the miss says nothing about the next month (correlation +0.02). A hindsight yardstick scores
    26.6% on the rows where the forecast scores 27.0%: the forecast is close to what is predictable. Plan
    with P10–P90 ranges and review the exception list.

The Data health page adds an accounting finding: all 380 unrecoverable ERP rows are Latin America
Aftermarket and Export, March–May 2023, one closed migration incident (kept missing, never zero).

---

## 1. Quick start

Python 3.12. Commands are for Windows (PowerShell or Git Bash); on Linux/macOS use `.venv/bin/` instead of
`.venv/Scripts/`.

```bash
python -m venv .venv                              # with several Pythons on Windows: py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .

# data/raw/ already contains the seven provided competition CSVs

.venv/Scripts/python -m celeris.pipeline          # all stages, ~10 min on a laptop
.venv/Scripts/python -m pytest -q                 # tests (dashboard pages too, once outputs exist)
.venv/Scripts/python -m ruff check .              # lint
.venv/Scripts/python -m ruff format --check .     # format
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

**Known limitations.**

* **Under-forecast bias (−3.5%).** It comes from the 2022 and 2023 origins, after which demand grew about 7%
  in a year while the forecast stayed flat. A smooth SKU-level growth path fitted with the rest of the model
  is the leading idea; the versions tested so far failed on some folds and were not adopted (model log).
* **Which series run high is not predictable from history.** Knowing each series' true total over the
  forecast months would cut WAPE from 27.2% to 24.2%, but the series-level errors are idiosyncratic. Ranges
  and the exception list are the planning answer.
* **Regional seasons beyond the events calendar** (for example Asia Pacific October, India's monsoon and
  festive months) still show in backtest errors by region and month. A region × month season was tested and
  gave no gain, so it was not adopted.
* **Backordered units counted twice.** Where a backorder is shipped in a month absent from the stockout
  file, that month's sales already include it: 13k units, 0.11% of reconstructed demand. Subtracting this
  carry-over is a small correction for a later version; the current forecast and backtest use the same
  truth definition throughout.
* **Single-event findings.** Pre-buying (one large increase in seven winters), the strike and the capacity
  increase each rest on one event, and the 16 lost accounts all fall in one year. The dashboard marks each.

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
* **How the forecast works** follows one SKU in one region through the method: recorded orders, the
  monthly demand behind them and its forecast, and the forecast turned back into orders with P10–P90, next
  to its own backtest error.
* **Data health** shows one SKU in one region as delivered next to its clean version, the ERP missing-row incident,
  then one real raw record per kind of error. The *Anomaly monitor* explains errors versus real events.
  *Stockouts & lost sales* shows losses by cause and family; its Method box holds the stockout accounting.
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
