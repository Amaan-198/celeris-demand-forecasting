# Dashboard guide

A complete reference to the Celeris demand-planning dashboard: every page, every chart and every control,
what it shows, how to read it, and where its numbers come from. Every figure on screen is read from the
pipeline outputs (`python -m celeris.pipeline`); nothing is typed in by hand.

Start the dashboard with `streamlit run dashboard/app.py` after running the pipeline. The screenshots
show all series with no filter applied, in full colour; regenerate them with `python docs/screenshots.py`
(see the script for setup).

**Contents:** [Layout](#layout-and-navigation) · [Reading key](#reading-key) · [Coverage](#coverage) ·
[Executive overview](#executive-overview) · [What the data hides](#what-the-data-hides) ·
[Data health](#data-health) ·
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
| **Top bar** | Product mark (*Celeris demand planning*, with the hatched forecast swatch) and four groups: *Start here* (Executive overview, What the data hides), *Read the history*, *Check the forecast*, *Make a plan*. Page order is unchanged. A *Next* link at the foot follows this sequence; Data download returns to the overview. |
| **Page header** | Serif title and a computed summary sentence with the key numbers in bold. |
| **Shared filter bar** | Five multi-select filters, *Family → SKU → Region → Channel → Customer*. They cascade: each one only offers values that exist within the filters to its left. Selections persist when you change page, and every chart, figure and table on the page follows them. *Reset* clears all five. Three pages show all series and have no filter bar: *What the data hides* (patterns across the whole history), *Macro drivers & EV shift* (whole families) and *Launches & end-of-life* (follows SKU successions). |
| **KPI cards** | Label, figure, change against a meaningful baseline where one exists, and a context line. Trend cards add a small chart. Text wraps; at high zoom the grid becomes fewer columns. Counts without a comparable baseline have no invented delta. |
| **Section heading** | States the finding the section shows (for example *Indicator links don't hold: 17 of 56 reverse direction between the two periods*), computed for the current filter. The grey line under it, where there is one, adds what the heading cannot: how to read the chart or where the data comes from. |
| **Method box** | A collapsed box labelled *Method* under a chart: formulas, multipliers and test scores behind it. Click to open. |
| **Chart toolbar** | Appears top right of a chart on hover: zoom (drag a box), reset axes, download as PNG. Every chart keeps a line free for it, so it never covers the legend or the data. Double-click a chart to reset its zoom. |
| **Series labels** | Headlines use the line colours and values are labelled directly. A legend remains for categorical markers, stacked causes, and timelines with several encodings; click to hide or show a series. |
| **Tables** | Sortable by clicking a column header; wide tables scroll sideways. A dash (–) means no value. |
| **Empty selection** | When the filters leave nothing to show, the page says so in a blue note instead of drawing an empty chart (for example a SKU that ended before the forecast window shows its history with *No forecast for this selection*). |

## Reading key

These conventions hold on every page, so they are explained once here.

| Element | Meaning |
|---|---|
| **Diagonal hatching over a date range** | The forecast window (Nov 2026 – May 2028), labelled *Forecast* or *Given*. Hatching is the drafting convention for a projection; it appears on every chart that reaches into the forecast. |
| **Grey line or bars** | History. Demand is *unconstrained*: requested units where a stockout was recorded, shipped units otherwise. Grey bars are history or counts of data. |
| **Blue** | In charts, the forecast: P50 line or bars, and blue figures in the KPI cards. Interface controls (selected buttons, links) use the same blue accent. |
| **Light blue band / whiskers / bars** | Forecast uncertainty: P10–P90 band or whiskers, or the buffer above P50. Non-final methods in the accuracy comparison are grey. Aggregate ranges come from backtest errors *of that aggregate*, not from summing row ranges. |
| **Thin red sliver under history** | Stockout shortfall: demand that shipments missed. Red lines are requested units in stockout months. |
| **Amber** | Something to act on or that was wrong: planner exceptions, overdue purchase orders, corrected raw values, master-data conflicts, zero months nothing explains. Anomaly outliers are near-black diamonds. |
| **Calendar grid** | Year × month cells, darker = lower than a normal month for that group (a centred 13-month median); grey cells are history, blue cells the forecast, on one scale. Used on *What the data hides* and the *Demand explorer*. |
| **"In the forecast." line** | A blue-ruled line under a discovery: what that pattern changed in the forecast. |
| **Olive** | A what-if scenario (dashed or dotted line, dots). |
| **Peach tint** | A highlighted event period behind a chart. |
| **Light grey vertical band** | On the Anomaly monitor: a month with no units recorded ("units missing", never drawn as zero). |
| **Family colours** | Fixed colours identify product families in the treemap. Ranked bars use one colour because the axis names each category; lifecycle compares predecessor grey and successor blue. |

## Coverage

| Page | Problem-statement view | Main judging criteria |
|---|---|---|
| [Executive overview](#executive-overview) | Required: Executive overview | Insights, presentation / business impact |
| [What the data hides](#what-the-data-hides) | Additional | Problem understanding, insights, originality |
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

All five required views and all seven optional views are present, plus two additional pages (*What the data
hides*, *How the forecast works*).

---

## Executive overview

![Executive overview](img/executive.png)

**Answers:** how much will customers order over the next 19 months, how sure is it, what was found in the
data and what does it mean?

**KPI cards**

| Figure | Meaning |
|---|---|
| Forecast demand (blue) | Total P50 units over the window, with the change against the previous 19 months of history. |
| Forecast revenue | P50 units × list price including the announced 1-January increases, with the change against the previous 19 months. |
| Likely range (P10 – P90) | The range for the selection's total, from the backtest errors of that same aggregate (the context line says which method was used). |
| Backtest error (WAPE) | Error of the final model in the rolling-origin backtest, with its bias and the seasonal-naive score ("repeating last year") for comparison. |

**History and forecast timeline.** One line from 2019 into the forecast: grey history (demand),
blue P50 forecast in the hatched window, light blue P10–P90 band, and the red stockout sliver.
*Units / Revenue* (above the chart) switches the measure; the band is shown for units only.
*3Y / 5Y / All* (top left of the chart) set the time range. Hover shows each month's values. The note
below defines history (requested demand) and revenue.

**What the data hides** and **What it means for the next 19 months.** Two blocks of numbered notes,
recomputed for the current filter. Each note is one bold claim and one clause; a note that does not apply
to the selection is left out rather than shown as zero.

- What the data hides follows the story: lumpy ordering, units requested but never shipped, sudden lost
  accounts and the missed-month warning, then the recurring regional shutdown calendar.
- What it means: forecast error avoided against repeating last year, in units a year (error is not
  priced: it is not lost revenue); the change in EV-part and ICE-part demand; the largest customer event
  in the window (e.g. the Orion North American retooling) and the units it removes; the series on the
  planner review list and the units at stake.

Each row is one link to the page with the evidence: click anywhere on it, or Tab to it and press Enter.
Hover tints the row, turns the figure blue and moves the arrow; filters are kept.

**Where the forecast volume is** (heading: the biggest mover against the last 12 months). Four small
panels (family, region, channel, powertrain). Grey bars show average monthly forecast units; only the
largest mover in each panel is blue. A dark tick is its average over the last 12 months; the label is the change.
Each panel has its own scale. Hover gives the share of forecast units and the units before and after.

Source: `forecast_detailed`, `panel` + `train_clean` (history), `backtest_rows`, `model_card`,
`stockouts_clean`, `events`; findings in `celeris/analysis/findings.py`.
Demo: set *Family = Electrical Assemblies* and watch the notes and the mix change.

## What the data hides

*No filters (patterns across the whole history).*

![What the data hides](img/discoveries.png)

**Answers:** what was hidden in the sales history, how do we know, and what did it change in the forecast?

**Contents.** Ten findings in four chapters, with links to each section. Every finding gives
*What happens / Why it matters / What to do*, chart evidence, an *In the forecast* line and a Method box.
Single-event findings say so. The story covers the whole data set, independently of the shared filters.

1. **Orders arrive in lumps.** One quarterly buyer's orders (grey bars) and underlying monthly demand
   (blue step line), with a callout on an accumulated order. Alongside, order size versus months since the
   previous order, with the medians labelled on the one-, two- and three-month reference lines.
2. **Stockouts hide demand.** Requested (red) versus shipped (grey), with the shortfall shaded and a
   semiconductor-period callout. The aftermath chart compares 514 isolated episodes with 3,422 placebos:
   the next month includes backorders, with no lasting difference in months 2–7. Value the units lost,
   without adding unobserved permanent account damage. Cause/family breakdowns are on Stockouts.
3. **Aftermarket and Tier-1 Distributor pre-buy only before a large increase.** One highlighted winter against grey comparison
   winters, split by channel. Before the 9% January 2023 increase, Tier-1 Distributor and Aftermarket
   December orders were 1.42× and 1.44× their normal December; January 0.68× and 0.70×. Direct OEM and
   Export show no pre-buy. Each winter uses the same October–November baseline, then each channel's
   normal December/January. The headline states the channel contrast, all highlighted ratios are labelled
   (including Direct OEM January at 0.91×), and each grey-dot hover names its winter and price increase.
   One large increase is evidence for a timing shift, not new annual demand. The planning advice covers
   moving supply into December; announced window increases appear only in the In the forecast line.
4. **Accounts are lost suddenly.** Lost accounts' monthly profile beside the probability of never ordering
   again after missed months. Of monthly buyers missing two months, 13 of 44 never returned; after three,
   13 of 15. All 16 lost accounts stopped in March–December 2025. Call after the second miss; the model
   waits for nine months without an order or four missed expected order months.
5. **Customer shutdown and capacity changes are steps.** Nexon Europe strike and Helios India expansion,
   each against peers and each resting on one event. Nexon ordered 0.24× / 0.20× normal, losing 1.56 months;
   0.31 months returned over the next six, within noise. Helios rose 33% immediately and averaged 1.26×
   over the following 14 months. Plan Orion's retooling dip without a catch-up, and re-baseline new capacity.
6. **A replacement is a new product.** Six historical transitions: 5 change technology; only 4 of 25
   predecessor series retain customer and region. Combined old-plus-new demand in year two is 0.75–2.32×
   predecessor demand, with a 2–3 month handover. Do not copy the old volume or regional mix.
7. **Regional calendars and missing seasons.** Six year-by-month grids show recurring shutdowns and
   moving Lunar New Year/Ramadan. The region-by-month backtest panel shows the current forecast's seasonal
   misses, including Asia Pacific October and India monsoon/festive months. These remain review items;
   the tested region/month model change was not adopted.
8. **EV growth slows as adoption levels off.** EV (green) and ICE (grey) demand relative to Universal,
   solid in history and dashed in the forecast, with end labels. The given EV index has its own panel.
   The forecast averages +16% EV and −6% ICE monthly demand against the last year.
9. **Economic indicators do not lead reliably.** A pair's scaled 12-month changes with both period
   correlations. Of 56 links, 17 reverse direction and only 13 keep the same lead. Macro indicators
   drive what-if ranges rather than the point forecast; the Macro page has the complete map.
10. **What is left is noise.** A cloud of one month's deviation versus the next, correlation +0.02.
    A typical month is 23% from its usual level. The hindsight yardstick scores 26.6%; on matched rows,
    v1 scores 27.1% and v2 27.0%. Even knowing each series' total would reduce v2 all-series WAPE only
    from 27.2% to 24.2%. Use P10–P90 ranges and review exceptions.

The four chapters are *Orders are not demand* (1–3), *Customers change suddenly* (4–6),
*The calendar and the market* (7–9), and *What is left* (10).

Source: pipeline panel, latent demand, forecast, backtest, stockouts, SKU master, events, macro and insight
outputs. Evidence lives in `celeris/analysis/discoveries.py` and `celeris/analysis/customers.py`.
The ERP rows finding is on Data health; the backorder double count is on Stockouts & lost sales.

## Data health

![Data health](img/data_health.png)

**Answers:** what was wrong with the raw ERP extract, how much of it, and what was done?

**KPI cards.** Raw rows in `train.csv`; clean rows (one per month × SKU × region, after reloaded
duplicates are dropped); rows corrected, with the number of fixes in the anomaly register (one row can
need several); issue types found and the files they were found in. The note below explains why the
history used for forecasting has slightly fewer rows than the clean file: rows whose units could not be
recovered stay missing (never zero), and stockout months without a sales row are added.

**One series as delivered and after cleaning** (heading: how many rows had wrong or missing units). Pick a
series with fixed units (the one with the most kinds of fix is first). Amber: the units as the extract
delivered them (a break where they were blank); grey: after cleaning; circles mark the fixed months,
and hover gives the recorded value and the fix. Units were checked against revenue ÷ list price: a
power-of-ten slip, a sign error or a blank that revenue can fill is fixed; a value that reconciles is kept.

**Distinct values, raw and clean** (heading: total distinct labels before and after). For each key field
(sales channel, region, customer, SKU, date) a dumbbell from the number of distinct values in the raw
extract (amber dot) to the number after cleaning (grey dot), on a log scale. Every extra value was a
spelling, format or typo variant of a real one. The notes beside it count reloaded rows, rows with no
units and rows with no region, and say what was done with each.

**One ERP migration explains the missing units.** All 380 unrecoverable rows are Latin America
Aftermarket (81–83 per month) and Export (44–45 per month), March–May 2023. A small table gives each
channel and month. These stay missing, never zero; this is one closed data incident, not recurring demand.
The evidence covers the whole data set independently of the page filters.

**Raw vs clean** (heading: the number of kinds of error). One row per kind of data error, largest first:
how many rows had it (bar), and one real record showing the raw value as delivered next to the clean
value. Examples are records loaded once (so the raw row is unambiguous) and, where possible, records where
no other fix touched the same field. Quotes mark stray spaces. The record ID is in the last column.

**All issue types by file** (collapsed). The full list from `reports/data_quality.json`: kind (dates,
duplicates, labels and keys, missing values, units, prices and revenue, macro indicators), issue, file,
rows affected and the action taken.

A closing note counts the corrected macro-indicator values (growth rates stored as fractions, a PMI value
off by ×10, a duplicated month, gaps) and what was done; indicators feed the what-if scenarios only.

Source: `dq_report`, `train_raw` (raw extract), `train_clean` (per-row `dq_flags`; descriptions in
`celeris/data/clean.py`; examples and the as-delivered series in `celeris/analysis/cleaning_examples.py`),
`anomaly_register`.
Demo: hover the circles on the first series, then read *Raw vs clean*: the 2062 year, the ×10 units and the
negative units are the stories.

## Demand explorer

![Demand explorer](img/demand_explorer.png)

**Answers:** where does demand come from, and how does it behave?

**KPI cards.** Demand in the last 12 months; series with history (including series that ended
before the forecast, so more than the 3,068 forecast series); customers and channels; the share of
series-months with no order in the last year.

**Where the volume is.** Treemap of the last 12 months' demand. Blocks are product families (fixed
family colours); inside each, tiles by the breakdown chosen above the chart: *Region* (default),
*Channel*, *Customer* or *SKU*. Area is demand; each tile shows its units. With *SKU* the first view
shows only the family blocks (about 600 SKU tiles would be unreadable): click a family to open it, and
click the bar at the top to go back. Hover gives units and share of the total.

**One SKU's lifecycle.** With a single SKU selected: its monthly demand with the launch and end-of-life
dates as dotted lines and its lifecycle status. Otherwise a one-line note (the selection's monthly total is
on the Executive overview).

**Seasonality.** The selection's calendar grid (years × months, darker = below a normal month), and beside
it the lowest month of the last four years. Select a region to see its shutdown month.

**Zero-order months, by cause** (heading: the share explained). Zero months per year, stacked by cause:
a month outside the customer's ordering cycle, a plant-shutdown month, after a lost account's last order,
or none of these (amber). A missing row is not a zero and is not counted.

**Ordering cycle** (heading: share of series that do not order every month). Series by current cycle
(monthly, every second month, quarterly, 2 of every 3 months), with a six-month pattern of each beside it.
Table, one row per series: SKU, region, customer, channel, powertrain, ordering cycle, demand class
(Syntetos–Boylan, last 36 months; the header explains it on hover), ADI (average months between
orders), CV² (variability of order sizes), launch, end of life, status and the SKU it replaces.

Source: `panel`, `train_clean`, `latent_demand`, `anomaly_register`, `intermittency`, `sku_master`;
calendar and zero-month causes in `celeris/analysis/discoveries.py`.
Demo: set *Region = Europe* and watch August darken; switch the treemap to *Customer* for concentration.

## Anomaly monitor

![Anomaly monitor](img/anomaly_monitor.png)

**Answers:** which points were flagged, why, and what was done about each?

**KPI cards.** Register entries by category: data errors (fixed in cleaning; one entry per fix, so
the context line also gives the number of rows), real events (stockouts, cycle changes, one-offs,
events: modelled, not removed), outliers (kept: unusual but no evidence of error), master-data conflicts
(the SKU master contradicts the transactions).

**Flagged points on a series.** Pick a series; the page opens on the one that needed the most kinds of
correction (counted by kind, so one issue repeated on every row does not dominate; ties go to more kinds of
unit fix), and each option shows its number of fixes and of real events. The chart shows:

- shipped units (grey line);
- requested units in stockout months (red dotted line);
- months with no units recorded as light grey bands (*Units missing (not zero)*); the line breaks there,
  and hovering the band gives the register's reason;
- one marker per flagged point: amber ✕ data error (fixed), grey ● real event (modelled), near-black ◆
  outlier (kept), amber ■ master-data conflict. Shapes distinguish categories without extra colours.

Hover a marker for its type, reason and action (unit fixes also give the value as recorded); click a legend
entry to hide a category. Amber-ruled notes under the chart state the series' ordering-cycle changes,
customer switches, holiday shutdowns or lost account.

**How each kind was told apart** (heading: how many real or unusual points were kept). One row per kind
of entry: category, number of entries, how it was recognised (the rule behind the flag) and what was done.
Data errors are one row; Data health shows each kind with a real record.

**Anomaly register.** *This series* or *Whole register*, and an optional type filter. One row per entry:
id, category, type, month (or from/to), SKU, region, customer, observed and expected values, reason,
action, source file. Columns with no values for the rows shown are hidden. Up to 5,000 rows are shown;
the full file is `outputs/anomalies/anomaly_register.csv` (also on *Data download*).

Source: `anomaly_register` (built in `celeris/analysis/anomalies.py`, which also holds the rules table),
`panel`, `train_raw`.
Demo: hover the dotted stockout segment, then the lost-account months at the end.

## Stockouts & lost sales

![Stockouts & lost sales](img/stockouts.png)

**Answers:** how much demand did shipments hide, and why?

**KPI cards.** Stockout months recorded (plus suspected ones missing from the file); fill rate in
those months (shipped ÷ (requested + carried in)); units never shipped and their share of what was
asked for; units backordered (shipped a month late).

**Shortfall by recorded cause.** Sorted horizontal bars of units never shipped (red) and shipped a
month late (grey), with values labelled; hover gives the number of months. The line beside it names the
main cause and family, and the share shipped late. A second ranked bar chart shows lost units by family.
The requested-versus-shipped timeline lives on *What the data hides*, so this page focuses on where to act.

**Backorders counted twice.** Across the full data set, 13.3k units (0.11% of reconstructed demand) are
counted twice when a backorder arrives in a following month absent from the stockout file. The what/why/do
block explains the accounting and the planned correction. The current forecast and backtest keep their
existing truth definition; the correction is a later model item. Method gives the accounting identity
and the bound by next-month shipments. This evidence is independent of page filters.

**All recorded stockout months** (collapsed). Month, SKU, region, family, requested, carried in,
shipped, backordered, lost, fill rate (grey bar; blank when nothing was requested), days out of stock and
the recorded reason. The note counts records in months the customer does not order in, which have no fill
rate.

**The stockout file is incomplete** (heading: how many more months look like stockouts). The detection
rule (a shortfall below 0.6× the usual level and a catch-up above 1.3× the next month, inside a supply
constraint) and, collapsed, the list: month, SKU, region, customer, shipped and the usual level.

Why it matters: the forecast is trained on requested units, so it predicts what customers will ask for,
not what was shipped. Source: `stockouts_clean`, `anomaly_register`, `events`.

## Macro drivers & EV shift

*No filters (whole families).*

![Macro drivers & EV shift](img/drivers.png)

**Answers:** which economic indicator leads which product family, does that hold over time, and how
does demand follow EV adoption?

**KPI cards.** How many of the 56 family × indicator pairs reverse direction between 2019–2022 and
2023–2026; how many keep the same best lead (chance alone would give about 1 in 7); the most that any
indicator explains of month-to-month demand changes (r², since 2022); the fitted effect of one EV-index
point on EV parts (and ICE parts) that the forecast uses.

**Lead/lag map, two periods.** Two stacked heatmaps on one colour scale, families (rows) ×
indicators (columns), for 2019–2022 and 2023–2026. Each cell is the strongest correlation between the
12-month change in the family's demand and the earlier change in the indicator, at a lead of 0–6
months (blue positive, amber negative, darker = stronger; the small figure is the lead). A reliable
leading indicator would keep its colour and lead from left to right; many cells change colour. *Method*
gives the measures, why leads near 12 months are left out (they mirror last year's change), and the
backtest result that keeps indicators out of the point forecast.

**See one pair over time.** Pick a family and an indicator: both 12-month changes, scaled to the same
spread so they share one axis, with the indicator shifted by its best lead; the two periods are shaded
and labelled with their correlation. The link beside the pickers opens an indicator shock on *What-if
scenarios*, reported as a range.

**EV parts move with the EV adoption index.** Monthly demand of EV parts (green) and ICE parts (grey)
relative to Universal parts, against the EV adoption index of the same month (log scale, 1× = same as
Universal). The text beside it gives the per-point effects the forecast uses; how this plays out over time
and in the window is on *What the data hides*.

Source: `leadlag`, `leadlag_mom`, `leadlag_stability`, `family_index`, `ev_index`, `macro_clean`,
`model_card` (computed in `celeris/analysis/insights.py` and `discoveries.py`).

## How the forecast works

![How the forecast works](img/forecast_method.png)

**Answers:** how does the method turn lumpy orders into a forecast, shown on one real series?

**Controls.** *Ordering cycle* (quarterly is the default, where the method matters most; then every
second month, 2 of every 3 months, monthly) and *Series* (largest first by the last 12 months' demand;
lost accounts and new launches are not offered).

**KPI cards.** The series' ordering cycle and the months it orders in; the monthly demand behind
its orders (average of the last 12 months); its 19-month forecast with P10–P90; its own backtest error
against repeating last year.

**Three-step chart** (one time axis, the last three years plus the window):

1. *Orders as recorded*: grey bars, what the customer actually ordered (a quarterly buyer orders
   about three months of demand at once, then nothing).
2. *The monthly demand behind them, and its forecast*: each order spread over the months it covers
   (grey step line over the faded orders), and the model's forecast of that monthly demand (blue
   step line in the hatched window). This steady level is what is forecast, not the lumps.
3. *The forecast turned back into orders*: the monthly forecast re-collected into the series' order
   months (blue bars with P10–P90 whiskers), continuing the faded order history. These are the
   order pattern used for the submission; each submitted row is then rounded to whole units.

**What shapes this forecast.** Only the factors that apply to this series: how lumps are spread back
(non-monthly cycles), the level (recent months count most, one-off orders capped, shared season and
pre-buying), holidays in the window, customer events, end of life, EV/ICE exposure, and the blend with
the global LightGBM model, listed under the chart.

Source: `panel`, `latent_demand` (history), `forecast_detailed` (`latent_demand`, `P10/P50/P90`),
`backtest_rows`, `model_card`. Method: `celeris/models/structural.py`.
Demo: the opening of the demo video; then switch to *Monthly* to show the same steps on a steady buyer.

## Forecast & accuracy

![Forecast & accuracy](img/forecast_accuracy.png)

**Answers:** how good is the forecast, measured honestly, and where is it weaker?

**KPI cards.** Backtest WAPE of the final model and how much lower it is than seasonal naive; bias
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
12-month mean, Croston, SBA, TSB) in grey; hover adds the bias. Beside it, one line each on why
flat methods lose, why the blend, and the noise floor: how far a typical month is from its usual level, and
the error of a hindsight yardstick (median of the six months either side) next to the blend's error on the
same backtest rows of monthly buyers (the same measure as on *What the data hides*).

**Where the error is.** The toggle chooses the model for all charts in this section and the replay
(final, structural, LightGBM, seasonal naive).

- *By product family* and *By region*: WAPE as bars (value inside) and bias as dots on a stem (left =
  under-forecast, right = over-forecast). The note under the region chart explains Middle East &
  Africa: the region opened in 2022 and was still ramping up at the early origins.
- *WAPE by months ahead* (blue) and *Bias by months ahead* (grey, zero line): error barely grows with
  the horizon. The note names the largest single monthly miss and, when it is one, the pre-buy that
  caused it (December 2022, ahead of the 9 % increase, which no earlier year showed).

**Backtest replay** (heading: at how many origins the selected model beats repeating last year).
The chart opens on the most recent origin; *Play* steps through all of them from the first, and the
slider picks one. Each frame shows actual
demand (grey), the forecast made at that origin (blue) and seasonal naive (grey dotted), with that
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

**KPI cards.** Launches in the forecast window (SKU list); end-of-life SKUs in the window; forecast
units from the launches (blue: they have no history, so regional prior × learned ramp); months for a
launch to reach mature volume and where it starts.

**Predecessors fade before end of life while successors ramp up.** Pick a predecessor → successor pair
(from `Replaces_SKU`; the window's pairs first, then past transitions with their launch month). Units per
month over all regions: predecessor in grey, successor in blue, solid for history and dashed for the
forecast. The dashed line starts at the last actual month and is drawn only while the SKU is on sale.
Dotted vertical lines mark the successor's launch and the predecessor's end of life, each labelled with
its month (the earlier event's label to the left of its line, the later one's to the right). The window
is hatched. The note below explains why a successor without history starts well below its predecessor:
it starts from the usual launch level in its region, which tested more accurate than the predecessor's
volume.

**Launch ramp and phase-out** (heading: the learned starting level, maturity month and final-month share).

- *Launch ramp*: share of mature volume by month since launch (blue bars; dotted line = 100 %).
- *Phase-out before end of life*: share of normal volume in the six months up to the end-of-life month
  (grey bars).

Both are learned from past transitions. Method explains the regional prior and why a predecessor's
volume is a poor starting point. The chart values come from the current model card.

Historical launch validation (v1 development): median log error was 0.40 using predecessor volume
versus 0.20 using the regional prior; WAPE was 1.00 forecasting zero versus 0.74 on series launched after
a backtest origin. These are the original launch-method tests, not a fresh v2 locked-origin evaluation.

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
- *Monthly forecast, base and scenario*: blue base forecast; olive dashed line if demand responds as
  in 2023–26 and olive dotted line if it responds as in 2019–22, with the range between them shaded.
- *Impact by family*: per family, the change under each estimate (filled dot 2023–26, open dot
  2019–22) joined by a bar, with values labelled. If every effect is zero, a message replaces the empty chart.
- Why a range: each family's sensitivity is estimated separately on 2019–22 and 2023–26, and the
  halves disagree (the first is dominated by the 2020–21 swing). A link too weak to count (|r| below
  0.3) or with the wrong economic sign (e.g. demand rising as PMI falls) counts as no effect; the note under
  the chart names those families for each period.
  Sensitivities and rules are under *Method*.

**EV adoption.** *Change in index points* (default −5) and *From*. Uses the forecast model's own
per-point effects (EV parts up, ICE parts down, Universal parts unchanged; values under *Method*).
Readout: base, scenario and difference; the chart shows one olive dashed scenario line, and *Impact by
family* is a signed bar per family.

**Price increase.** A slider for the 1-January increase in the first January of the window (default:
the announced increase, e.g. 4.5 % for 2027). Uses the forecast model's own rule: only the 9 % increase
of 2023 moved orders, so pre-buying applies only from the model's threshold up (the fitted timing shift spread across
November–February, scaled by the size; the observed channel-specific pre-buy is a December event) and a smaller increase changes nothing.
The note says where the history cannot tell; the per-point effects are under *Method*.
The observed Aftermarket and Tier-1 Distributor timing shift and the model's pooled pre-buy effect are distinct: the
current model does not yet fit separate channel responses. Neither announced window increase reaches
its threshold. A zero-demand selection has no positive base for a scenario or procurement comparison
and shows an explanatory message instead of undefined percentages.

Source: `elasticities` (per period), `model_card`, `macro_clean`, `forecast_detailed`; logic in
`celeris/planning/scenarios.py`.

## Procurement plan

![Procurement plan](img/procurement.png)

**Answers:** what to buy per SKU and month, and when the order should go out.

**Controls.** *Service level* (P50, P80, P90, P95; default P90: the plan covers demand in that share of
months, judged on past forecast errors) and *Supplier lead time* (0–6 months, default 2).

**KPI cards.** Planned units to the chosen level (blue); the buffer above expected demand, in units
and as % of P50; the plan's value at selling price (list prices with the announced increases); SKUs
planned (regions and customers pooled). The note compares the plan with the chosen quantile of total
demand, estimated separately from aggregate backtest errors. These need not match: each SKU is covered
on its own, while SKU errors can offset in a total.

**Purchase releases by month.** Stacked bars per release month (delivery month minus lead time):
expected demand (P50, blue) and the buffer to the chosen level (light blue). Releases that fall before
the planning date are framed in amber and labelled *Overdue*: those orders are already late and need
expediting (the note says how many months are affected). With zero lead time, releases fall in their
delivery month and the page confirms that none are overdue.

**Plan by SKU.** *SKUs shown* (10–600, default 25) sets how many rows; largest SKUs first. Each row: SKU,
family and total (pinned), then the units to release in each month (scroll sideways).
*Download the full plan (CSV)* exports every SKU and month.

The note: the buffer comes from backtest errors at SKU × month level, and pooling regions makes it
tighter than summing row-level P90s. The multipliers by forecast size are under *Method*.
Logic: `celeris/planning/procurement.py`.

## Planner exceptions

![Planner exceptions](img/exceptions.png)

**Answers:** which series should a planner look at before the forecast is used?

**KPI cards.** Series to review (of all series in the selection); units at stake (gap between the
forecast and the recent run-rate over the window); lost accounts (forecast set to zero); large moves
(forecast ±30 % against the last 12 months).

**Why series are flagged.** Amber bars: series per reason. Wrapped labels keep a fixed pixel gap before
the bars. **Click a bar** to list only those series;
double-click the chart to show all again (the note above the table says which filter is active).

**The list** (largest units at stake first). SKU, region, customer, the reason, then units at stake,
change, recent and forecast monthly demand (a dash for launches without recent demand), and family.
The reason precedes the secondary context so it remains visible on narrower screens.
*Download this list (CSV)* exports it with plain numbers and the channel.

Reasons: lost account (forecast set to zero), launch without history, end of life in the window,
customer event in the window, ordering-cycle change in the last 6 months, new customer or one-off order
in the last 12 months, forecast at least 30 % above or below recent demand.
Logic: `celeris/planning/exceptions.py`.

## Data download

![Data download](img/downloads.png)

Seven CSV extracts and the data-quality report, each with a *Download* button. The line at the top
repeats the active filters; forecast, history, backtest and register follow them. Macro correlations and
intermittency cover the whole data set. Files are generated when you click:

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

## UI verification, 29 Nov 2026

All 14 pages were visually reviewed at 1440px and 960px, including the full story and its footer.
Key control checks covered all ordering cycles, accuracy model toggles, revenue, macro/EV/price
scenarios, procurement at P50 with zero lead time and P95 with six months, and exception-bar selection
and reset. The full suite passed **93 tests**; `ruff check` and `ruff format --check` passed.

The screenshot utility captures each page twice and keeps the second image. Its optional geometry
audit checks SVG text bounds, title/annotation collisions, KPI overflow and rendered exceptions; both
14-page sweeps passed. It supplements visual review: labels can still cover data or be clipped inside
a plot without crossing the figure's outer bounds.

```powershell
.venv/Scripts/python docs/screenshots.py --url http://localhost:8599 --audit
.venv/Scripts/python docs/screenshots.py --url http://localhost:8599 --width 960 --out outputs/ui-narrow --audit
```

**Local memory check (Windows).** From a fresh server, a 14-page 960px sweep using the menu peaked at
1.30 GiB resident memory, with 2.02 GiB private allocation at the end. After the 1440px sweep and focused
browser checks, the resident peak was 1.84 GiB, with 2.56 GiB private allocation at the end. Resident
memory and private allocation measure different things. These workloads include screenshot sessions;
they do not establish a Streamlit Cloud memory budget. No v2 deployment was performed. The cascading
filters now cache distinct relationships instead of copying the complete history and forecast for
each of five controls on every rerun.
