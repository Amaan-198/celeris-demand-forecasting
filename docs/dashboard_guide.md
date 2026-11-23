# Dashboard guide

A complete reference to the Celeris demand-planning dashboard: every page, every chart and every control,
what it shows, how to read it, and where its numbers come from. Every figure on screen is read from the
pipeline outputs (`python -m celeris.pipeline`); nothing is typed in by hand.

Start the dashboard with `streamlit run dashboard/app.py` after running the pipeline. The screenshots
show all series with no filter applied; regenerate them with `python docs/screenshots.py` (see the script
for setup).

**Contents:** [Layout](#layout-and-navigation) · [Reading key](#reading-key) · [Coverage](#coverage) ·
[Executive overview](#executive-overview) · [Data health](#data-health) ·
[Demand explorer](#demand-explorer) · [Anomaly monitor](#anomaly-monitor) ·
[Stockouts & lost sales](#stockouts--lost-sales) · [Macro drivers & EV shift](#macro-drivers--ev-shift) ·
[How the forecast works](#how-the-forecast-works) · [Forecast & accuracy](#forecast--accuracy) ·
[Launches & end-of-life](#launches--end-of-life) · [What-if scenarios](#what-if-scenarios) ·
[Procurement plan](#procurement-plan) · [Planner exceptions](#planner-exceptions) ·
[Data download](#data-download)

---

## Layout and navigation

| Element | What it does |
|---|---|
| **Top bar** | Product mark (*Celeris demand planning*, with the hatched forecast swatch) and the menu in four groups: *Overview*, *History*, *Forecast*, *Planning*. Each group opens a list of its pages. |
| **Page header** | Page title and a one-line description of what the page answers. |
| **Shared filter bar** | Five multi-select filters, *Family → SKU → Region → Channel → Customer*. They cascade: each one only offers values that exist within the filters to its left. Selections persist when you change page, and every chart, figure and table on the page follows them. *Reset* clears all five. Two pages show all series and have no filter bar: *Macro drivers & EV shift* (whole families) and *Launches & end-of-life* (follows SKU successions). |
| **Readout strip** | The ruled row of headline figures under the filters (label, figure, one-line context). A context line that does not fit is cut with an ellipsis and shows its full text on hover. On narrow screens or at high zoom a four-figure strip becomes 2 × 2. |
| **Section heading** | States the finding the section shows (for example *Macro lead times don't hold: only 13 of 56 pairs keep their lag*), computed for the current filter. The grey line under it, where there is one, adds what the heading cannot: how to read the chart or where the data comes from. |
| **Method box** | A collapsed box labelled *Method* under a chart: formulas, multipliers and test scores behind it. Click to open. |
| **Chart toolbar** | Appears top right of a chart on hover: zoom (drag a box), reset axes, download as PNG. Every chart keeps a line free for it, so it never covers the legend or the data. Double-click a chart to reset its zoom. |
| **Legends** | Click a legend entry to hide or show that series; double-click to show only that series. |
| **Tables** | Sortable by clicking a column header; wide tables scroll sideways. A dash (–) means no value. |
| **Empty selection** | When the filters leave nothing to show, the page says so in a blue note instead of drawing an empty chart (for example a SKU that ended before the forecast window shows its history with *No forecast for this selection*). |

## Reading key

These conventions hold on every page, so they are explained once here.

| Element | Meaning |
|---|---|
| **Diagonal hatching over a date range** | The forecast window (Nov 2026 – May 2028), labelled *Forecast* or *Given for the forecast window*. Hatching is the drafting convention for a projection; it appears on every chart that reaches into the forecast. (On the lag chart of *Macro drivers*, hatching over leads 7–12 marks base effects instead; it is labelled there.) |
| **Graphite line or bars** | History. Demand is *unconstrained*: requested units where a stockout was recorded, shipped units otherwise. Grey bars are history or counts of data. |
| **Blue** | In charts, the forecast: P50 line or bars, and blue figures in the readout strip. Interface controls (selected buttons, links) use the same blue accent. |
| **Light blue band / whiskers / bars** | Uncertainty or comparison around the forecast: P10–P90 band or whiskers, the buffer above P50, the non-final methods in the accuracy comparison. Aggregate P10–P90 come from backtest errors *of that aggregate*, not from summing row ranges (a sum of P90s is far too wide). |
| **Thin red sliver under history** | Stockout shortfall: demand that shipments missed. Red lines are requested units in stockout months. |
| **Amber** | Something to act on or that was wrong: planner exceptions, purchase orders already overdue, raw values that were corrected, outliers kept for review. |
| **Violet** | A what-if scenario (dashed or dotted line, dots). |
| **Light grey vertical band** | On the Anomaly monitor: a month with no units recorded ("units missing", never drawn as zero). On *Stockouts*: a supply-constraint period from the events calendar. |
| **Family colours** | Product families keep one fixed colour from a colour-blind-safe palette wherever colour identifies them (treemap, lifecycle). Ranked bar charts use one colour, because the axis already names each bar. |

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

**Answers:** how much will customers order over the next 19 months, how sure is it, and what should a
manager know?

**Readout strip**

| Figure | Meaning |
|---|---|
| Forecast demand (blue) | Total P50 units over the window, with the change against the previous 19 months of history. |
| Forecast revenue | P50 units × list price including the announced 1-January increases, with the change against the previous 19 months. |
| Likely range (P10 – P90) | The range for the selection's total, from the backtest errors of that same aggregate (the context line says which method was used). |
| Backtest error (WAPE) | Error of the final model in the rolling-origin backtest, with its bias and the seasonal-naive score ("repeating last year") for comparison. |

**History and forecast timeline.** One line from 2019 into the forecast: graphite history (demand),
blue P50 forecast in the hatched window, light blue P10–P90 band, and the red stockout sliver.
*Units / Revenue* (above the chart) switches the measure; the band is shown for units only.
*3Y / 5Y / All* (top left of the chart) set the time range. Hover shows each month's values. The note
below defines history (requested demand) and revenue.

**Key findings.** Up to six numbered notes, recomputed for the current filter. Each note is one bold
claim and one clause; a note that does not apply to the selection is left out rather than shown as
zero:

1. forecast error avoided against repeating last year, in units a year (error is not priced: it is
   not lost revenue);
2. the January order swing around the first price increase in the window, against a year with no
   increase, with the December pre-buy;
3. the change in EV-part and ICE-part demand against the last 12 months;
4. the largest customer event in the window (e.g. the Orion North American retooling) and the units it
   removes;
5. units asked for but never shipped in history;
6. the number of series on the planner review list and the units at stake.

Each row is one link to the page with the evidence: click anywhere on it, or Tab to it and press Enter.
Hover tints the row, turns the figure blue and moves the arrow; filters are kept.

**Where the forecast volume is.** Four ranked bar charts, two per row: product family and region, then
channel and powertrain. The bar is the share of forecast units; the black figure is that share and the
grey figure the change in average monthly demand against the last 12 months (`new` = no history). Hover
gives the monthly units before and after.

Source: `forecast_detailed`, `panel` + `train_clean` (history), `backtest_rows`, `model_card`,
`stockouts_clean`, `events`; findings in `celeris/analysis/findings.py`.
Demo: set *Family = Electrical Assemblies* and watch the findings and the mix change.

## Data health

![Data health](img/data_health.png)

**Answers:** what was wrong with the raw ERP extract, how much of it, and what was done?

**Readout strip.** Raw rows in `train.csv`; clean rows (one per month × SKU × region, after reloaded
duplicates are dropped); rows corrected, with the number of fixes in the anomaly register (one row can
need several); issue types found and the files they were found in. The note below explains why the
history used for forecasting has slightly fewer rows than the clean file: rows whose units could not be
recovered stay missing (never zero), and stockout months without a sales row are added.

**Issue table** (heading: the two largest kinds of fix and their share). One row per issue: kind
(dates, duplicates, labels and keys, missing values, units, prices and revenue, macro indicators), the
issue, the file, rows affected (grey bar and count) and the action taken. Machine-readable version:
`reports/data_quality.json`.

**Distinct values, raw and clean** (heading: total distinct labels before and after). For each key field
(sales channel, region, customer, SKU, date) a dumbbell from the number of distinct values in the raw
extract (amber dot) to the number after cleaning (graphite dot), on a log scale. Every extra value was a
spelling, format or typo variant of a real one. The notes beside it count reloaded rows, rows with no
units and rows with no region, and say what was done with each.

**Raw vs clean** (heading: how many rows had wrong or missing units). One row per kind of data error,
largest first: how many rows had it (bar), and one real record showing the raw value as delivered next to
the clean value. Every row is a visible change; examples are records loaded once (so the raw row is
unambiguous) and, where possible, records where no other fix touched the same field. Quotes mark stray
spaces. The record ID is in the last column.

**Macro indicators.** Pick an indicator: the clean monthly series (graphite line) and every raw value
that was corrected (amber circles; hover shows raw → clean), for example growth rates stored as
fractions and a PMI value off by ×10. The hatched band marks the months given for the forecast window.
The note counts the corrections and says that indicators feed scenarios, not the point forecast.

Source: `dq_report`, `train_raw` (raw extract), `train_clean` (per-row `dq_flags`; descriptions in
`celeris/data/clean.py`, examples in `celeris/analysis/cleaning_examples.py`), `anomaly_register`, `macro_raw`, `macro_clean`.
Demo: read *Raw vs clean* top to bottom: the 2062 year, the ×10 units and the negative units are the stories.

## Demand explorer

![Demand explorer](img/demand_explorer.png)

**Answers:** where does demand come from, and how does it behave?

**Readout strip.** Demand in the last 12 months; series with history (including series that ended
before the forecast, so more than the 3,068 forecast series); customers and channels; the share of
series-months with no order in the last year.

**Where the volume is.** Treemap of the last 12 months' demand. Blocks are product families (fixed
family colours); inside each, tiles by the breakdown chosen above the chart: *Region* (default),
*Channel*, *Customer* or *SKU*. Area is demand; each tile shows its units. With *SKU* the first view
shows only the family blocks (about 600 SKU tiles would be unreadable): click a family to open it, and
click the bar at the top to go back. Hover gives units and share of the total.

**Monthly demand.** The selection's monthly history (graphite) with the red stockout sliver and
*3Y / 5Y / All*. With a single SKU selected, its launch and end-of-life dates are marked with dotted
lines.

**Seasonality.** Demand by calendar month relative to an average month (2022 onwards, after the
2020–21 swing): graphite bars above average, grey below. The note names what shapes it: ordering
cycles, plant shutdowns (EU August, NA July, Lunar New Year, Ramadan) and pre-buying before January
price increases.

**Zero-order months.** Heatmap of the share of series that ordered nothing, by year (rows) and month
(columns); darker grey = more zeros. Off-cycle months of every-second-month and quarterly buyers are
true zeros; a missing row is not a zero.

**Ordering pattern and lifecycle** (heading: share of series that do not order every month).

- *Ordering cycle*: how many series order monthly, every second month, quarterly or 2 of every 3
  months, detected per series.
- *Intermittency class*: Syntetos–Boylan class from the last 36 months (smooth, intermittent, erratic,
  lumpy, or insufficient history).
- Table, one row per series: SKU, region, customer, channel, powertrain, ordering cycle, class, ADI
  (average months between orders), CV² (variability of order sizes), launch, end of life, status and
  the SKU it replaces.

Source: `panel`, `train_clean`, `intermittency`, `sku_master`.
Demo: switch the treemap to *Customer* to show concentration.

## Anomaly monitor

![Anomaly monitor](img/anomaly_monitor.png)

**Answers:** which points were flagged, why, and what was done about each?

**Readout strip.** Register entries by category: data errors (fixed in cleaning; one entry per fix, so
the context line also gives the number of rows), real events (stockouts, cycle changes, one-offs,
events: modelled, not removed), outliers (kept: unusual but no evidence of error), master-data conflicts
(the SKU master contradicts the transactions).

**Flagged points on a series.** Pick a series; the most eventful one is preselected and each option
shows its number of events. The chart shows:

- shipped units (graphite line);
- requested units in stockout months (red dotted line);
- months with no units recorded as light grey bands (*Units missing (not zero)*); the line breaks there,
  and hovering the band gives the register's reason;
- one marker per flagged point: red ✕ data error (fixed), green ● real event (modelled), amber ◆
  outlier (kept), violet ■ master-data conflict.

Hover a marker for its type, reason and action; click a legend entry to hide a category. Amber-ruled
notes under the chart state the series' ordering-cycle changes, customer switches, holiday shutdowns or
lost account.

**What was flagged** (heading: share of entries that are data errors). Entries per type for the five
largest types of each category (the rest folded into *other … (n types)*), coloured by category, on a
log scale (label variants run to thousands, master-data conflicts to a handful).

**Anomaly register.** *This series* or *Whole register*, and an optional type filter. One row per entry:
id, category, type, month (or from/to), SKU, region, customer, observed and expected values, reason,
action, source file. Columns with no values for the rows shown are hidden. Up to 5,000 rows are shown;
the full file is `outputs/anomalies/anomaly_register.csv` (also on *Data download*).

Source: `anomaly_register` (built in `celeris/analysis/anomalies.py`), `panel`.
Demo: hover a dotted stockout segment, then a customer-switch marker.

## Stockouts & lost sales

![Stockouts & lost sales](img/stockouts.png)

**Answers:** how much demand did shipments hide, and why?

**Readout strip.** Stockout months recorded (plus suspected ones missing from the file); fill rate in
those months (shipped ÷ (requested + carried in)); units never shipped and their share of what was
asked for; units back-ordered (shipped a month late).

**Requested against shipped** (heading: share of requested units the stockouts hid). Monthly totals
over stockout months only: requested (red line), shipped (graphite line), and the shaded gap between
them. Supply-constraint periods from the events calendar are grey bands with their label at the bottom
(the 2021–22 semiconductor allocation for Electrical Assemblies dominates).

**Shortfall by cause.** Lost (red) and back-ordered (light blue) units per recorded reason; hover gives
the number of months. **Lost units by family.** Ranked grey bars.

**Recorded stockout months** (largest shortfall first). Month, SKU, region, family, requested, carried
in, shipped, back-ordered, lost, fill rate (grey bar; blank when nothing was requested), days out of
stock and the recorded reason. The note counts records in off-cycle months, which have no fill rate.

**Suspected but not recorded** (heading: how many). Months with a shortfall followed by a catch-up the
next month during a supply constraint that the stockout file does not list (it is known to be
incomplete): month, SKU, region, customer, shipped and the usual level.

Why it matters: the forecast is trained on requested units, so it predicts what customers will ask for,
not what was shipped. Source: `stockouts_clean`, `anomaly_register`, `events`.

## Macro drivers & EV shift

*No filters (whole families).*

![Macro drivers & EV shift](img/drivers.png)

**Answers:** which economic indicator leads which product family, does that hold over time, and how
fast is demand moving to EV parts?

**Readout strip.** Correlation of EV-part demand (relative to Universal parts) with the EV adoption
index, and the same for ICE parts; how many of the 56 family × indicator pairs keep the same best lead
in 2019–22 and 2023–26; how many reverse direction; the most that any indicator explains of
month-to-month demand changes (r², since 2022).

**Lead/lag map.** Heatmap, families (rows) × indicators (columns). Each cell is the strongest
correlation between the change in the family's demand and the earlier change in the indicator, at a
lead of 0–6 months: blue positive, red negative, darker = stronger; the small figure is the lead in
months. Leads beyond 6 are left out, because on 12-month changes they mostly mirror last year's change
(the 2020 collapse echoing in 2021). The toggle above switches between year-over-year changes
(2019–2026) and month-over-month changes (2022–2026).

**Correlation by lag.** Pick a family and an indicator (pickers on the left). Bars are the correlation
at each lead of 0–12 months: graphite where it is outside the grey band, which is what pure noise would
produce (±2/√n), light grey inside it. Leads 7–12 are hatched (*base effect*) and are not used anywhere.

**Macro lead times don't hold** (heading gives the count). Scatter, one dot per family × indicator pair:
its best lead in 2019–22 (x) against 2023–26 (y), slightly jittered so overlapping pairs stay visible.
A stable link would sit on the dotted diagonal; few do, little more than the 1 in 7 expected by chance.
Hollow dots also reverse direction. Hover names the pair with both leads and correlations. The link
beside the chart opens a PMI shock as a range on *What-if scenarios*.

**EV parts grow in step with EV adoption.** Left: monthly demand of EV parts (green) and ICE parts
(orange) relative to Universal parts, against the EV adoption index (log scale, 1× = same as Universal).
Right: the EV adoption index over time, given through May 2028 (hatched in the forecast window). The
index levels off, so EV growth slows instead of compounding; the fitted effect per index point and the
rejected per-SKU trend lines are under *Method*.

Source: `leadlag`, `leadlag_mom`, `leadlag_stability`, `ev_index`, `macro_clean`, `model_card`
(computed in `celeris/analysis/insights.py`).

## How the forecast works

![How the forecast works](img/forecast_method.png)

**Answers:** how does the method turn lumpy orders into a forecast, shown on one real series?

**Controls.** *Ordering cycle* (quarterly is the default, where the method matters most; then every
second month, 2 of every 3 months, monthly) and *Series* (largest first by the last 12 months' demand;
lost accounts and new launches are not offered).

**Readout strip.** The series' ordering cycle and the months it orders in; the monthly demand behind
its orders (average of the last 12 months); its 19-month forecast with P10–P90; its own backtest error
against repeating last year.

**Three-step chart** (one time axis, the last three years plus the window):

1. *Orders as recorded*: graphite bars, what the customer actually ordered (a quarterly buyer orders
   about three months of demand at once, then nothing).
2. *The monthly demand behind them, and its forecast*: each order spread over the months it covers
   (graphite step line over the faded orders), and the model's forecast of that monthly demand (blue
   step line in the hatched window). This steady level is what is forecast, not the lumps.
3. *The forecast turned back into orders*: the monthly forecast re-collected into the series' order
   months (blue bars with P10–P90 whiskers), continuing the faded order history. These are the
   submitted numbers.

**What shapes this forecast.** Only the factors that apply to this series: how lumps are spread back
(non-monthly cycles), the level (recent months count most, one-off orders capped, shared season and
pre-buying), holidays in the window, customer events, end of life, EV/ICE exposure, and the blend with
the global LightGBM model.

Source: `panel`, `latent_demand` (history), `forecast_detailed` (`latent_demand`, `P10/P50/P90`),
`backtest_rows`, `model_card`. Method: `celeris/models/structural.py`.
Demo: the opening of the demo video; then switch to *Monthly* to show the same steps on a steady buyer.

## Forecast & accuracy

![Forecast & accuracy](img/forecast_accuracy.png)

**Answers:** how good is the forecast, measured honestly, and where is it weaker?

**Readout strip.** Backtest WAPE of the final model and how much lower it is than seasonal naive; bias
(negative = forecast below actuals); rows scored (origins × up to 19 months); the WAPE when the blend
weight for each origin is chosen on the other origins only (computed on all series; the context line
says so when a filter is on).

**Timeline with backtest forecasts.** History, forecast and range as on the overview, plus dotted blue
paths: what the method forecast 1–12 months ahead from each October origin, drawn over what actually
happened. Each path starts on the history line at its origin month. The note says the scores below use
the full 19 months.

**Validation** (heading: the design). Origins in October like the real one, 19 months ahead, using only
what was known at each origin (ordering cycles and every model part re-fitted inside each fold), scored
against requested demand. The WAPE and bias formulas are under *Method*.

**Error by method.** WAPE of the final blend (blue), its two members and the benchmarks (seasonal naive,
12-month mean, Croston, SBA, TSB) in light blue; hover adds the bias. Beside it, one line each on why
flat methods lose, why the blend, and where the noise floor is.

**Where the error is.** The toggle chooses the model for all charts in this section and the replay
(final, structural, LightGBM, seasonal naive).

- *By product family* and *By region*: WAPE as bars (value inside) and bias as dots on a stem (left =
  under-forecast, right = over-forecast). The note under the region chart explains Middle East &
  Africa: the region opened in 2022 and was still ramping up at the early origins.
- *WAPE by months ahead* (blue) and *Bias by months ahead* (graphite, zero line): error barely grows with
  the horizon; winter months carry the pre-buy swing (note below).

**Backtest replay** (heading: at how many origins the selected model beats repeating last year).
*Play* steps through the origins; the slider picks one. Each frame shows actual
demand (graphite), the forecast made at that origin (blue) and seasonal naive (grey dotted), with that
origin's WAPE for both in the title.

**Forecasts are bottom-up** (heading: the submitted total and its gap to the unrounded P50, which comes
only from rounding each row to whole units). Every family, region, channel or customer total is a sum of
the same SKU × region × month rows; aggregate ranges come from the backtest errors of that aggregate.

Source: `backtest_rows`, `backtest_metrics` (`celeris/evaluation/backtest.py`), `forecast_detailed`.
Demo: press *Play* on the replay.

## Launches & end-of-life

*No filters (follows SKU successions).*

![Launches & end-of-life](img/lifecycle.png)

**Answers:** how are new SKUs without history, and SKUs reaching end of life, forecast?

**Readout strip.** Launches in the forecast window (SKU list); end-of-life SKUs in the window; forecast
units from the launches (blue: they have no history, so regional prior × learned ramp); months for a
launch to reach mature volume and where it starts.

**Predecessors fade before end of life while successors ramp up.** Pick a predecessor → successor pair
(from `Replaces_SKU`; the window's pairs first, then past transitions with their launch month). Units per
month over all regions: predecessor in orange, successor in green, solid for history and dashed for the
forecast. The dashed line starts at the last actual month and is drawn only while the SKU is on sale.
Dotted vertical lines mark the successor's launch and the predecessor's end of life, each labelled with
its month (the earlier event's label to the left of its line, the later one's to the right). The window
is hatched. The note below explains why a successor without history starts well below its predecessor:
it starts from the usual launch level in its region, which tested more accurate than the predecessor's
volume.

**Launches start from the regional prior** (heading: the launch error test result).

- *Launch ramp*: share of mature volume by month since launch (green bars; dotted line = 100 %).
- *Phase-out before end of life*: share of normal volume in the six months up to the end-of-life month
  (orange bars).

Both are learned from past transitions. *Method* gives how launches are levelled and the test
(median log error 0.40 for the predecessor's volume against 0.20 for the regional prior; WAPE 1.00 →
0.74 on series that started after a backtest origin).

Source: `sku_master`, `panel`, `forecast_detailed`, `model_card` (`launch_ramp_log`, `eol_fade_log`).

## What-if scenarios

![What-if scenarios](img/what_if.png)

**Answers:** how would the forecast respond to an economic shock, a change in EV adoption or a
different price increase? None of the scenarios change the submitted forecast.

The toggle at the top chooses the scenario type.

**Economic indicator** (default).

- Controls: *Indicator* (PMI, new vehicle orders, auto production growth, industrial utilisation,
  vehicle inventory days, raw material cost, fuel price), *Change in points* (default −3 for PMI, −5
  otherwise) and *From* (first month of the shock).
- Readout: base forecast; the scenario total as a range; the difference in % (both estimates, and the
  2023–26 one on its own).
- *Monthly forecast, base and scenario*: blue base forecast; violet dashed line if demand responds as
  in 2023–26 and violet dotted line if it responds as in 2019–22, with the range between them shaded.
- *Impact by family*: per family, the change under each estimate (filled dot 2023–26, open dot
  2019–22) joined by a bar.
- Why a range: each family's sensitivity is estimated separately on 2019–22 and 2023–26, and the
  halves disagree (the first is dominated by the 2020–21 swing). A link with the wrong economic sign
  (e.g. demand rising as PMI falls) counts as no effect; the note under the chart names those families.
  Sensitivities and rules are under *Method*.

**EV adoption.** *Change in index points* (default −5) and *From*. Uses the forecast model's own
per-point effects (EV parts up, ICE parts down, Universal parts unchanged; values under *Method*).
Readout: base, scenario and difference; the chart shows one violet dashed scenario line, and *Impact by
family* is a signed bar per family.

**Price increase.** A slider for the 1-January increase in the first January of the window (default:
the announced increase, e.g. 4.5 % for 2027). Uses the pre-buying effects the model learned from the
2019–2026 increases: orders up in November–December, down in January–February, in proportion to the
size; the per-point effects are under *Method*.

Source: `elasticities` (per period), `model_card`, `macro_clean`, `forecast_detailed`; logic in
`celeris/planning/scenarios.py`.

## Procurement plan

![Procurement plan](img/procurement.png)

**Answers:** what to buy per SKU and month, and when the order should go out.

**Controls.** *Service level* (P50, P80, P90, P95; default P90: the plan covers demand in that share of
months, judged on past forecast errors) and *Supplier lead time* (0–6 months, default 2).

**Readout strip.** Planned units to the chosen level (blue); the buffer above expected demand, in units
and as % of P50; the plan's value at selling price (list prices with the announced increases); SKUs
planned (regions and customers pooled).

**Purchase releases by month.** Stacked bars per release month (delivery month minus lead time):
expected demand (P50, blue) and the buffer to the chosen level (light blue). Releases that fall before
the planning date are framed in amber and labelled *Overdue*: those orders are already late and need
expediting (the note says how many months are affected).

**Plan by SKU.** *SKUs shown* (10–600, default 25) sets how many rows; largest SKUs first. Each row: SKU,
family and total (pinned), then the units to release in each month (scroll sideways).
*Download the full plan (CSV)* exports every SKU and month.

The note: the buffer comes from backtest errors at SKU × month level, and pooling regions makes it
tighter than summing row-level P90s. The multipliers by forecast size are under *Method*.
Logic: `celeris/planning/procurement.py`.

## Planner exceptions

![Planner exceptions](img/exceptions.png)

**Answers:** which series should a planner look at before the forecast is used?

**Readout strip.** Series to review (of all series in the selection); units at stake (gap between the
forecast and the recent run-rate over the window); lost accounts (forecast set to zero); large moves
(forecast ±30 % against the last 12 months).

**Why series are flagged.** Amber bars: series per reason. **Click a bar** to list only those series;
double-click the chart to show all again (the note above the table says which filter is active).

**The list** (largest units at stake first). SKU, region, customer, units at stake, change, recent and
forecast monthly demand (a dash for launches without recent demand), short tags for every reason it was
flagged, and family. *Download this list (CSV)* exports it with plain numbers and the channel.

Reasons: lost account (forecast set to zero), launch without history, end of life in the window,
customer event in the window, ordering-cycle change in the last 6 months, new customer or one-off order
in the last 12 months, forecast at least 30 % above or below recent demand.
Logic: `celeris/planning/exceptions.py`.

## Data download

![Data download](img/downloads.png)

Every pipeline output as CSV, filtered by the shared filters (the line at the top repeats the active
filters), each with its row count and a *Download* button; files are generated when you click:

| File | Contents |
|---|---|
| `forecast_detailed.csv` | Forecast with P10/P50/P90, revenue and the flags that explain each row |
| `submission.csv` | The submission file: Date, SKU_ID, Region, Units_Sold_Forecast |
| `history_clean.csv` | Clean history with unconstrained demand |
| `anomaly_register.csv` | The anomaly register |
| `backtest_rows.csv` | Backtest forecasts and actuals, all methods |
| `leadlag.csv` | Macro lead/lag correlations |
| `intermittency.csv` | Ordering cycle and intermittency class per series |
| `data_quality.json` | The data-quality report (not filtered) |
