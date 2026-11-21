# Dashboard guide

What every page and chart of the Celeris dashboard shows, how to read it, and where its numbers
come from. Every figure on screen is read from the pipeline outputs (`python -m celeris.pipeline`);
nothing is typed in by hand. The screenshots below show all series with no filter applied;
regenerate them with `python docs/screenshots.py` (see the script for setup).

Start the dashboard with `streamlit run dashboard/app.py` after running the pipeline.

## Reading key

These conventions hold on every page, so they are explained once here.

| Element | Meaning |
|---|---|
| **Hatched band** | The forecast window (Nov 2026 – May 2028). Diagonal hatching is the drafting convention for a projection; it appears on every chart that reaches into the forecast. |
| **Graphite line or bars** | History. Demand is *unconstrained*: requested units where a stockout was recorded, shipped units otherwise. |
| **Blue** | In charts, the forecast (P50 line or bars). Interface controls (selected buttons, links) use the same blue accent. |
| **Light blue band / whiskers** | P10–P90 range. For aggregates the band comes from backtest errors *of that aggregate*, not from summing row ranges (a sum of P90s is far too wide). |
| **Thin red sliver under history** | Stockout shortfall: demand that shipments missed. |
| **Amber** | Something a planner should act on (exceptions, purchase orders already overdue). Not used for anything else. |
| **Violet, dashed** | A what-if scenario. |
| **Graphite / grey bars** | History and counts of data; blue bars are shares of the forecast. Product families keep one fixed colour from a colour-blind-safe palette wherever a legend is needed. |
| **Readout strip** | The ruled row of headline figures under the filters. A blue figure is a forecast figure. |
| **Section headings** | State the finding the section shows (e.g. *Macro lead times don't hold*), computed from the data for the current filter. |
| **Method** | A collapsed box under a chart with the formulas, multipliers and test scores behind it. |
| **Shared filters** | Family → SKU → region → channel → customer, cascading (each narrows the next). They persist across pages; *Reset* clears them. Pages marked *no filters* below show all series. |

## Coverage

| Page | Problem-statement view | Main judging criteria |
|---|---|---|
| [Executive overview](#executive-overview) | Required: Executive overview | Insights, presentation / business impact |
| [Data health](#data-health) | Required: Data health | Data preparation |
| [Demand explorer](#demand-explorer) | Required: Demand explorer | Problem understanding |
| [Anomaly monitor](#anomaly-monitor) | Required: Anomaly monitor | Data preparation |
| [Stockouts & lost sales](#stockouts--lost-sales) | Optional: stockouts and lost sales | Problem understanding |
| [Macro drivers & EV shift](#macro-drivers--ev-shift) | Optional: macro lead/lag heatmap | Insights |
| [How the forecast works](#how-the-forecast-works) | Additional | Originality, model, presentation |
| [Forecast & accuracy](#forecast--accuracy) | Required: Forecast & accuracy | Model performance & validation |
| [Launches & end-of-life](#launches--end-of-life) | Optional: lifecycle (EOL and launches) | Model (Expert tier: launches, EOL) |
| [What-if scenarios](#what-if-scenarios) | Optional: what-if (e.g. PMI −3) | Insights |
| [Procurement plan](#procurement-plan) | Optional: procurement plan from P90 | Business impact |
| [Planner exceptions](#planner-exceptions) | Optional: exception list for planners | Usability, business impact |
| [Data download](#data-download) | Optional: data download | Usability |

All five required views and all seven optional views are present.

---

## Executive overview

![Executive overview](img/executive.png)

**Answers:** how much will customers order over the next 19 months, how sure is it, and what should
a manager know?

- **Readout strip.** Forecast units and revenue for the window, each compared with the previous 19
  months; the likely range (P10–P90) for the selection; the backtest error (WAPE) with its bias and
  the seasonal-naive benchmark for comparison.
- **History and forecast timeline.** Monthly demand from 2019 into the forecast, with the P10–P90 band
  and the stockout sliver. *Units / Revenue* switches the measure (revenue = P50 units × list price
  with the announced 1-January increases). *3Y / 5Y / All* zooms.
- **Key findings.** Numbered notes, computed for the current filter, each linked to the page with the
  evidence: forecast error avoided against repeating last year (in units; error is not priced, as it
  is not lost revenue), the
  order swing around the January price increase, the EV shift, the largest customer event in the
  window, unshipped demand in history, and the size of the planner review list. A finding that does
  not apply to the selection is left out rather than shown as zero.
  Each row is one link: click anywhere on it (or Tab to it and press Enter) to open the evidence page
  with the same filters.
- **Where the forecast volume is.** Share of forecast units by family, region, channel and powertrain;
  the grey figure next to each bar is the change in average monthly demand against the last 12 months
  (`new` = no history).

Source: `forecast_detailed`, `panel` + `train_clean` (history), `backtest_rows`, `model_card`,
`stockouts_clean`, `events`; findings in `celeris/analysis/findings.py`.
Demo: set *Family = Electrical Assemblies* and watch the findings and the mix change.

## Data health

![Data health](img/data_health.png)

**Answers:** what was wrong with the raw ERP extract, how much of it, and what was done?

- **Readout strip.** Raw rows, clean rows (one per month × SKU × region), rows with at least one fix
  (and the number of fixes in the anomaly register: one row can need several), number of issue types.
  The note below explains why the history used for forecasting has slightly fewer rows than the clean
  file: rows whose units could not be recovered stay missing, and stockout months without a sales row
  are added.
- **Issue table** (heading: the two largest kinds of fix and their share). Kind, issue, file, rows
  affected (bar) and the action taken. Machine-readable version: `reports/data_quality.json`.
- **Distinct values, before and after** (heading: total distinct labels raw and clean). For each key field, the number of distinct values in the raw
  extract (amber) and after cleaning (graphite), on a log scale. Every extra value was a spelling,
  format or typo variant. The notes beside it cover reloaded rows, missing units and missing regions.
- **One record, before and after.** A raw record next to its clean row, field by field (changed fields
  in bold), with each fix named. The picker lists the records that needed the most fixes. Only
  records loaded once are offered, so the before/after pair is unambiguous.
- **Macro indicators.** Pick an indicator: the clean series (line) and every raw value that was
  corrected (amber circles), e.g. growth rates stored as fractions and a PMI value off by ×10.

Source: `dq_report`, `train_raw` (raw extract), `train_clean` (per-row `dq_flags`; descriptions in
`celeris/data/clean.py`), `anomaly_register`, `macro_raw`, `macro_clean`.
Demo: open *One record, before and after* and walk through the bold fields.

## Demand explorer

![Demand explorer](img/demand_explorer.png)

**Answers:** where does demand come from, and how does it behave?

- **Readout strip.** Demand in the last 12 months, number of series with history (including series
  that ended before the forecast, so more than the 3,068 forecast series), customers, share of
  zero-order months.
- **Where the volume is.** Treemap of the last 12 months' demand: family → region (default), channel,
  customer or SKU (switch above the chart). With *SKU*, the first view shows only the family blocks;
  click a family to see its SKUs. Click the top bar to go back.
- **Monthly demand.** The selection's history; with a single SKU selected, its launch and end-of-life
  dates are marked.
- **Seasonality.** Demand by calendar month relative to an average month (2022 onwards, after the
  2020–21 swing): graphite bars above average, grey below. Ordering cycles, plant shutdowns and pre-buying before January price rises shape it.
- **Zero-order months.** Share of series that ordered nothing, by year and month (darker = more). Off-cycle months of
  every-second-month and quarterly buyers are true zeros; a missing row is not a zero.
- **Ordering pattern and lifecycle** (heading: share of series that do not order every month). How
  many series order monthly, every second month, quarterly or
  2 of every 3 months (detected per series), their intermittency class (Syntetos–Boylan, from ADI and
  CV²), and a table per series with launch, end of life, status and predecessor.

Source: `panel`, `train_clean`, `intermittency`, `sku_master`.
Demo: switch the treemap to *Customer* to show concentration.

## Anomaly monitor

![Anomaly monitor](img/anomaly_monitor.png)

**Answers:** which points were flagged, why, and what was done about each?

- **Readout strip.** Register entries by category: data errors (fixed in cleaning; one entry per fix,
  so more entries than corrected rows), real events (modelled, not removed), statistical outliers (kept:
  unusual but no evidence of error), master-data conflicts.
- **Flagged points on a series.** Pick a series (the most eventful one is preselected): shipped units,
  requested units in stockout months (dotted red), and a marker per flagged point by category. Hover a
  marker for its type, reason and action; click a legend entry to hide a category. Notes below the
  chart state the series' ordering-cycle changes, customer switches, holiday shutdowns or lost account.
- **What was flagged.** Entries per type for the five largest types of each category (the rest folded
  into *other*), coloured by category: red data errors, green real events, amber outliers, violet
  master-data conflicts. Log scale: label variants run to thousands, master-data conflicts to a handful.
- **Anomaly register.** The register for this series or for everything, filterable by type. Columns
  with no values for the rows shown are hidden; a missing number shows as a dash. Full file:
  `outputs/anomalies/anomaly_register.csv`.

Source: `anomaly_register` (built in `celeris/analysis/anomalies.py`), `panel`.
Demo: hover a dotted stockout segment, then a customer-switch marker.

## Stockouts & lost sales

![Stockouts & lost sales](img/stockouts.png)

**Answers:** how much demand did shipments hide, and why?

- **Readout strip.** Recorded stockout months (plus suspected ones missing from the file), fill rate in
  those months, units never shipped, units back-ordered (shipped a month late).
- **Requested against shipped** (heading: share of requested units the stockouts hid). Monthly totals over stockout months only; the red area is the gap.
  Supply-constraint periods from the events calendar are shaded (the 2021–22 semiconductor allocation
  for Electrical Assemblies dominates).
- **Shortfall by cause** (lost vs back-ordered units) and **lost units by family.**
- **Recorded stockout months.** One row per record, largest shortfall first, with a fill rate computed
  from the units (blank when nothing was requested, e.g. off-cycle months).
- **Suspected, not recorded.** Months with a shortfall and a catch-up the next month during a supply
  constraint that the stockout file does not list (it is known to be incomplete). The shared reason is
  stated once in the heading, not on every row.

Why it matters: the forecast is trained on requested units, so it predicts what customers will ask
for, not what was shipped. Source: `stockouts_clean`, `anomaly_register`, `events`.

## Macro drivers & EV shift

*No filters (whole families).*

![Macro drivers & EV shift](img/drivers.png)

**Answers:** which economic indicator leads which product family, does that hold over time, and how
fast is demand moving to EV parts?

- **Readout strip.** Correlation of EV-part demand with the EV adoption index; how many family ×
  indicator pairs keep the same best lead in 2019–22 and 2023–26, and how many reverse direction; the
  most that any indicator explains of month-to-month demand changes (r², since 2022).
- **Lead/lag map.** For each family and indicator, the strongest correlation between the change in
  demand and the earlier change in the indicator (colour, blue positive / red negative) and the lead in
  months (0–6) at which it occurs. Longer leads are left out: on 12-month changes a lead near 12 mirrors
  last year's change (the 2020 collapse echoing in 2021). Toggle year-over-year (2019–2026) or
  month-over-month (2022–2026).
- **Correlation by lag.** Pick a family and an indicator: the correlation at each lead of 0–12 months.
  The grey band is what a pure-noise series would produce (±2/√n); bars inside it are not evidence.
  Leads 7–12 are hatched as base effects and are not used anywhere.
- **Macro lead times don't hold** (heading gives the count). Each dot is one family × indicator pair:
  its best lead in 2019–22 (x) against 2023–26 (y). Stable pairs would sit on the dotted diagonal; few
  do, little more than chance, and hollow dots also reverse direction. This is why indicators stay out
  of the point forecast and scenarios show a range.
- **The shift to electric vehicles.** Demand for EV and ICE parts relative to Universal parts against
  the EV adoption index, and the index itself (given through May 2028, hatched in the forecast window).
  The index levels off, so EV growth slows; the fitted effect per index point is under *Method*.

Source: `leadlag`, `leadlag_mom`, `leadlag_stability`, `ev_index`, `macro_clean`, `model_card`
(computed in `celeris/analysis/insights.py`).

## How the forecast works

![How the forecast works](img/forecast_method.png)

**Answers:** how does the method turn lumpy orders into a forecast, shown on one real series?

- **Ordering cycle and series.** Pick a cycle (quarterly is the default, where the method matters
  most) and a series, largest first.
- **Readout strip.** The series' detected ordering cycle and order months, the monthly demand behind
  its orders, its 19-month forecast with P10–P90, and its own backtest error against repeating last
  year.
- **1 Orders as recorded.** What the customer actually ordered: a quarterly buyer orders about three
  months of demand at once, then nothing.
- **2 The monthly demand behind them, and its forecast.** Each order spread over the months it
  covers (graphite step line over the faded orders), and the model's forecast of that monthly demand
  (blue, in the hatched window). This steady level is what is forecast, not the lumps.
- **3 The forecast turned back into orders.** The monthly forecast re-collected into the series' order
  months (blue bars with P10–P90 whiskers), continuing the order history. These are the submitted
  numbers.
- **What shapes this forecast.** Only the factors that apply to this series: the cycle, the level,
  holidays in the window, customer events, end of life, EV/ICE exposure, and the blend with the
  global LightGBM model.

Source: `panel`, `latent_demand` (history), `forecast_detailed` (`latent_demand`, `P10/P50/P90`),
`backtest_rows`, `model_card`. Method: `celeris/models/structural.py`.
Demo: the opening of the demo video; then switch to *Monthly* to show the same steps on a steady buyer.

## Forecast & accuracy

![Forecast & accuracy](img/forecast_accuracy.png)

**Answers:** how good is the forecast, measured honestly, and where is it weaker?

- **Readout strip.** Backtest WAPE and how much lower it is than seasonal naive, bias, rows scored, and
  the WAPE when the blend weight for each origin is chosen on the other three (no peeking).
- **Timeline with backtest forecasts.** History, forecast and range as on the overview, plus a dotted
  line: what the method forecast 1–12 months ahead from each October origin (2022–2025), drawn over
  what actually happened.
- **Validation.** Four origins in October like the real one, 19 months ahead each (the 2025 origin has
  12 months of actuals so far), using only information available at the origin (ordering cycles are
  re-estimated inside each fold), scored against unconstrained demand. Formulas under *Method*.
- **Error by method.** WAPE of the final blend, its two members and the benchmarks (seasonal naive,
  12-month mean, Croston, SBA, TSB), with one line each on why flat methods lose, why the blend, and
  where the noise floor is.
- **Where the error is.** WAPE (bars) and bias (dots; left = under-forecast) by family and region, for
  the model chosen above; then WAPE and bias by months ahead. The note under the region chart explains
  Middle East & Africa: the region opened in 2022 and was still ramping up at the early origins.
- **Backtest replay.** Press *Play* (or drag the slider) to step through the four origins: actual
  demand, the forecast made at that origin, and seasonal naive.
- **Forecasts add up** (heading gives the total and the largest difference, 0). The total is the same
  summed over SKU × region rows, families, business units, regions, channels and customers, because
  forecasts are bottom-up; the table is in the *Totals by level* box.

Source: `backtest_rows`, `backtest_metrics` (`celeris/evaluation/backtest.py`), `forecast_detailed`.
Demo: press *Play* on the replay.

## Launches & end-of-life

*No filters (follows SKU successions).*

![Launches & end-of-life](img/lifecycle.png)

**Answers:** how are new SKUs without history and SKUs reaching end of life forecast?

- **Readout strip.** Launches and end-of-life dates in the window, forecast units from launches, and
  how long a launch takes to reach mature volume.
- **Transitions.** Pick a predecessor → successor pair (from `Replaces_SKU`): both SKUs' history
  (solid) and forecast (dashed), with the launch and end-of-life dates marked (label and month beside
  each line: the earlier event's label to its left, the later one's to its right). The predecessor fades
  before its end of life; nothing sells after it; the successor ramps up.
- **Launch ramp** and **phase-out before end of life.** Share of mature volume by month since launch,
  and of normal volume in the months before end of life, both learned from past transitions. The
  heading gives the test result (launch error cut from 100 % to 74 % by the regional prior); the
  evidence is under *Method*.

Source: `sku_master`, `panel`, `forecast_detailed`, `model_card` (`launch_ramp_log`, `eol_fade_log`).

## What-if scenarios

![What-if scenarios](img/what_if.png)

**Answers:** how would the forecast respond to an economic shock, a change in EV adoption or a
different price increase?

- **Economic indicator** (e.g. PMI −3 from Nov 2026). Each family's sensitivity is estimated twice, on
  2019–22 and on 2023–26. The halves disagree (the first is dominated by the 2020–21 swing; some
  families even change sign), so the scenario is a **range**: the dashed line responds as in 2023–26,
  the dotted line as in 2019–22, and the readout gives both totals. *Impact by family* shows the same
  range per family (filled dot 2023–26, open dot 2019–22). A link with the wrong economic sign (e.g.
  demand rising as PMI falls, seen for two families in 2023–26) counts as no effect; the note under the
  chart names those families. Sensitivities and rules are under *Method*.
- **EV adoption.** Moves the EV adoption index; uses the forecast model's own per-point effects (EV
  parts up, ICE parts down, Universal parts unchanged).
- **Price increase.** A different 1-January increase than the announced one; uses the pre-buying
  effects the model learned from past increases (orders up in Nov–Dec, down in Jan–Feb).

None of these change the submitted forecast. Source: `elasticities` (per period), `model_card`,
`macro_clean`, `forecast_detailed`; logic in `celeris/planning/scenarios.py`.

## Procurement plan

![Procurement plan](img/procurement.png)

**Answers:** what to buy per SKU and month, and when should the order go out?

- **Service level** (P50–P95) and **supplier lead time** (0–6 months) set the plan.
- **Readout strip.** Planned units, buffer above expected demand, plan value at selling price, SKUs
  planned.
- **Purchase releases by month.** Expected demand (P50) plus buffer, placed in the release month (lead
  time before delivery). Releases that fall before the planning date are framed in amber: those
  orders are already late and need expediting.
- **Plan by SKU.** Units to release per month, largest SKUs first, with a CSV download of the full plan.

The buffer comes from the error of SKU × month forecasts in the backtest (regions and customers
pooled per SKU), so it is tighter than summing row-level P90s; the multipliers are under *Method*. Logic: `celeris/planning/procurement.py`.

## Planner exceptions

![Planner exceptions](img/exceptions.png)

**Answers:** which series should a planner look at before the forecast is used?

- **Readout strip.** Series to review, units at stake (gap between forecast and recent run-rate over
  the window), lost accounts, large moves (±30% against the last 12 months).
- **Why series are flagged.** Series per reason. **Click a bar** to list only those series; double-click
  the chart to show all again.
- **The list.** One row per series: units at stake (sort order), change, recent and forecast monthly
  demand, and short tags for every reason it was flagged. CSV download below.

Reasons: lost account (forecast set to zero), launch without history, end of life in the window,
customer event in the window, ordering-cycle change in the last 6 months, customer change or one-off
order in the last 12 months, forecast ±30% against recent demand. Logic: `celeris/planning/exceptions.py`.

## Data download

![Data download](img/downloads.png)

Every pipeline output as CSV, filtered by the shared filters, with its row count: the detailed
forecast (P10/P50/P90, revenue, flags), the submission file, clean history with unconstrained demand,
the anomaly register, backtest rows for all methods, macro lead/lag correlations, ordering cycle and
intermittency class per series, and the data-quality report (JSON).
