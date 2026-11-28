# v2 model log

Working log for the v2 model: validation protocol, every experiment that informed a decision, and
candidate findings with their evidence. v1 figures are kept next to v2 figures, never replaced.

## Validation protocol (v2)

- **Locked origin: 2025-10** (scored months 2025-11..2026-10). It is the origin most like the real task
  (2026-10) and is scored **once, at the end**. Checks against it are listed below.
- **Tuning origins: 2022-10, 2023-04, 2023-10, 2024-04, 2024-10**, 19-month horizon, scored only up to
  **2025-10**. With a 19-month horizon the windows overlap: without the cap, the 2024-10 fold would score
  2025-11..2026-05, which belongs to the locked origin.
- Enforced in code: experiments (`backtest --tag/--models`) use the tuning protocol by default
  (`Settings.tuning_protocol()` refuses settings that would leak into the locked window); only the plain
  `backtest` stage or `--final` scores the locked origin.
- Exploratory data analysis for model ideas used data up to 2025-10 where it was used to choose settings.
  Two early descriptive checks (autocorrelation of the SKU path) read the full history; they motivated an
  idea but did not set any parameter.

### Checks against the locked origin

| Date | What | Result |
|---|---|---|
| 2026-11-28 | v1 reproduction (default `backtest`, all four October origins) | v1 as submitted: 2025-10 fold WAPE 0.2578 (already known from v1) |
| 2026-11-29 | **v2 final** (entry ramp on; scored once, after all tuning) | 2025-10 fold WAPE **0.2580**, bias −0.76% (v1 0.2578, −1.10%) |

## v1 vs v2 (final, four October origins; truth = unconstrained demand)

| | v1 (submitted) | v2 |
|---|---|---|
| **ensemble WAPE, all four origins** | **0.2720** | **0.2718** |
| ensemble bias | −3.83% | −3.48% |
| structural WAPE / bias | 0.2742 / −3.89% | 0.2736 / −3.38% |
| 2022-10 ensemble | 0.2954 / −5.76% | 0.2942 / −5.48% |
| 2023-10 ensemble | 0.2669 / −8.76% | 0.2666 / −8.61% |
| 2024-10 ensemble | 0.2648 / +1.14% | 0.2656 / +1.78% |
| 2025-10 ensemble (**locked**) | 0.2578 / −1.10% | 0.2580 / −0.76% |
| MEA ensemble, 2022-10 / 2025-10 | 0.444 −34.5% / 0.316 −1.4% | 0.430 −31.3% / 0.318 +0.1% |
| tuning protocol ensemble | 0.2710 | 0.2704 |
| blend weight on LightGBM, chosen leave-one-origin-out | | 0.15-0.35 (honest score 0.2726) |
| P10-P90 coverage, held-out origin | 86% | 86.2% |
| 19-month forecast total | 2,732,887 units | 2,735,620 units (1,889 of 58,219 rows changed) |

**Reading:** the only change adopted (market-entry ramp) corrects the young MEA history; at the locked
origin MEA is 45 months old, so v2 accuracy is unchanged in practice (+0.0002) and the bias is slightly
smaller. The real forecast (origin 2026-10, MEA 57 months old) changes by +0.1% in total. The accuracy
level is the same as v1; v2's contribution is the evidence of *why* the remaining error is hard to reduce.

## Decisions

- **Adopted: market-entry ramp** (`structural.entry_ramp = true`). Principled (documented event), improves
  4 of 5 tuning folds (ensemble 2022-10 −0.0012, 2023-04 −0.0005, 2023-10 −0.0003, 2024-04 −0.0010;
  2024-10 +0.0007).
- **Rejected: SKU path on top of the series level.** Better on average (structural 0.2738 → 0.2729) but
  worse on two tuning folds (2023-10 +0.0006, 2024-10 +0.0018 vs entry ramp alone). Rule: a change must
  improve every tuning fold.
- **Rejected: joint fit, series offset × smooth SKU path** (`structural.path_lambda`), fitted together by
  alternating ratio estimators: best variant 0.2737 vs 0.2738 (no gain); rough paths are worse (λ=3: 0.2866).
- **Rejected: series levels pooled over SKU, region, customer, channel.** Series levels are idiosyncratic:
  after SKU + region + customer + channel effects, residual variance 0.134 vs sampling noise 0.003 of a
  34-month mean; the additive fit predicts the other half of a series' history 11× worse than the series'
  own mean.

## v1 baseline, reproduced (2026-11-28)

Default backtest, four October origins, unchanged v1 code and data:

| model | WAPE | bias |
|---|---|---|
| ensemble (v1 submitted) | **0.2720** | −3.83% |
| structural | 0.2742 | −3.89% |
| LightGBM | 0.2861 | −3.70% |
| seasonal naive | 0.3825 | −5.11% |

On the tuning protocol the same v1 settings score: structural **0.2748** (bias −5.5%), ensemble **0.2710**.

## Experiments (tuning protocol)

| tag | change | structural WAPE | ensemble WAPE |
|---|---|---|---|
| t_base | v1 settings | 0.2748 | 0.2710 |
| t_sku3_d100 | SKU path, half-life 3, no fading | 0.2761 | |
| t_sku3_d93 | SKU path, half-life 3, fades 0.93/month | 0.2739 | |
| t_sku6_d93 | SKU path, half-life 6, fades 0.93/month | 0.2744 | |
| t_sku6_d90_hl24 | SKU path 6 / 0.90, series half-life 24 | 0.2752 | |
| t_entry | market-entry ramp (MEA) | 0.2738 | |
| t_entry_r18 / r24 | entry ramp, ramp 18 / 24 months | 0.2738 | |
| te_v2a | entry ramp + SKU path 3 / 0.93 | 0.2729 | 0.2704 |
| ts_v2a | stacked LightGBM correcting the structural forecast (`stack`) alone | stack 0.2762 | |
| (rows of te_v2a + ts_v2a) | 3-way blend structural / LightGBM / stack, weights leave-one-origin-out (≈0.55 / 0.10 / 0.35) | | 0.2698 |
| t_cm_nvo | common macro response: New Vehicle Orders Index, lag 0, one coefficient for all | 0.2733 | |
| t_cm_pmi | common macro response: ISM PMI | 0.2741 | |
| t_cm_sel | common macro response, indicator and lag chosen by stepwise selection | **0.3879** (0.55 at 2023-10) | |
| j_l{3,12,48}_h{0,24}[_d97] | joint series offset × smooth SKU path, smoothness 3/12/48, series half-life flat/24, fading 1/0.97 | 0.2737-0.2866 | |
| te_entry | **v2: entry ramp only** | 0.2738 | **0.2704** |

LightGBM and the structural model make errors correlated at 0.93; the best fixed blend weight on LightGBM
is still 0.3 (0.2704; 0.2 → 0.2708, 0.4 → 0.2706).

## What the remaining error is made of (v1 structural, tuning origins 2022-10..2024-10)

- **Level vs shape.** Oracle per-series totals would cut WAPE 0.2777 → 0.2452; oracle per-SKU totals
  (same factor for all regions of an SKU) → 0.2657; oracle family or overall totals make it *worse*
  (0.2789 / 0.2809): WAPE rewards the median, so scaling everything up to remove the bias does not help.
- Series-total log errors: sd 0.244, of which an SKU-common part sd 0.157 and a within-SKU part sd 0.187.
- **What known-at-origin information predicts the level error: almost nothing.** Correlations of the
  19-month total log error with recent momentum, the last-6-month deviation or the previous year's growth
  are all below 0.11 in absolute value, at series and SKU level. The level estimator uses the history about
  as well as it can.
- **Ordering-cycle switches:** 42 series switch cycle once (Q→M 18, M→Q 17, M→B 6, T→Q 1), spread over
  customers, channels and months, none in 2024. Rows of series that switch inside the forecast window are
  0.33% of rows but 1.2% of absolute error (WAPE 0.70); series that switched in the 6 months before the
  origin: 0.17% of rows, 0.6% of error (WAPE 0.77). Unforecastable: part of the noise floor.

## Ideas tested and rejected (with evidence)

- **Per-SKU macro loadings.** SKU demand paths share a few common factors (PCA of SKU paths: PC1 31% of
  variance, PC2 7.7%, PC3 4.9%; shuffled data ~4% each). PC1 is EV adoption (corr 0.99 with the EV index),
  PC2 follows auto production YoY (−0.62) and industrial utilisation (+0.64), PC3 the fuel price index
  (−0.73). But per-SKU sensitivities do not forecast: fitted on 36 months before an origin and projected
  with the (known) future macro path, every variant is worse than "no change" unless the loadings are fully
  pooled by family × powertrain (MSE ratio vs no change: EV index alone 0.966 pooled, 1.32 per SKU; four
  indicators 0.985 pooled, 1.65 per SKU; all eight 1.64 even pooled). Split-half stability of per-SKU
  loadings: −0.25..+0.17 for every indicator except the EV index (+0.37, mostly the EV/ICE split; within
  powertrain 0.21 for EV SKUs, ~0 otherwise).
- **A common macro response.** Yearly aggregate demand moves with the New Vehicle Orders Index (2022-2026
  log changes −0.15/−0.01/+0.06/−0.04/+0.04 vs −0.08/−0.03/+0.06/−0.06/+0.06), but the monthly elasticity
  is not stable (1.62 on 2021-23, R² 0.50; 0.46 on 2024-25, R² 0.11) and several indicators correlate about
  equally (PMI 0.64, NVO 0.62). As one coefficient shared by all families it does not improve the backtest
  (0.2733 / 0.2741 vs 0.2729); letting the data pick indicator and lag is a disaster (0.3879).
- **Stacked correction model.** LightGBM trained on the ratio actual / structural forecast at 20+
  pseudo-origins (structural model refitted at each) scores 0.2762 alone, worse than the structural model;
  it loses on order months. As a third blend member it adds 0.0006 (0.2704 → 0.2698). Kept as a registered,
  tested option (`stack`), not adopted.
- **Customer-level drift.** Half-year level movements look strongly shared by customer (split-half corr
  0.98) but this is the MEA market entry: excluding MEA, the customer index sd is 0.028 and its
  autocorrelation is ~0 after 3 months.
- **Region / channel month-of-year effects.** Trend-robust estimates are moderately stable (split-half 0.52
  region, 0.30 channel) but fitted on 2021-01..2023-06 they cut out-of-sample squared error on
  2023-07..2025-10 by at most 0.8% (heavy shrinkage), and raise it without shrinkage.
- **Per-series median correction** (forecast the median, not the mean, per series noise level). Series
  noise varies (residual sd 5-95%: 0.20-0.49) but is only weakly stable (split-half 0.23); smaller series
  are noisier (0.35 vs 0.26). The implied correction differs ~3% between groups: second-order for WAPE.

## Findings, ranked (v2 investigation, 2026-11-29)

Ranking = surprise × strength of evidence × the planner decision it changes. Evidence below is the
recomputed dashboard measure from `analysis/customers.py` (29 Nov 2026), superseding the exploratory
baselines. Historical experiment results above retain their own stated protocol and are not dashboard scores.

| # | Finding | Evidence | Planner decision |
|---|---|---|---|
| 1 | Accounts are lost suddenly, at full volume; two missed months are the warning. | 16 losses, March–December 2025. Last-year orders 1.02× prior year; last three months 0.95×. Monthly buyers: after 2 missed months 13 of 44 never returned; after 3, 13 of 15. | Call after the second miss. The model waits for 9 months without an order or 4 missed expected orders; all 16 meet the 9-month rule, only 7 the missed-orders rule. |
| 2 | Pre-buying is a December timing shift in Aftermarket and Tier-1 Distributor, observed once. | Before the 9% January 2023 increase: Tier-1 Distributor December 1.42× normal / January 0.68×; Aftermarket 1.44× / 0.70×. Direct OEM 0.97× and Export 0.99× in December. Other winters 0.96–1.15×. Baseline: each winter's October–November, then the channel's other winters. | Plan roughly 40% extra December orders only for a large increase, offset in January; no new annual demand. The announced 4.5% / 4.0% window increases imply no pre-buy. |
| 3 | A customer shutdown is lost demand, with little or none deferred. | One event: Nexon Europe strike, October–November 2023, 0.24× / 0.20× normal; 1.56 months lost and +0.31 months over the next six, within noise. | Plan Orion retooling without a catch-up. |
| 4 | A replacement SKU is a new product. | 5 of 6 change technology; 4 of 25 predecessor series keep the same customer and region. Combined old+new year-two demand 0.75–2.32× predecessor demand; handover 2–3 months. | Forecast successors as launches; do not copy old volume or regional mix. |
| 5 | The calendar misses regional seasons, and the forecast inherits the miss. | Asia Pacific October, India monsoon/festive months and Latin America January show recurring deviations. Region-by-month backtest bias confirms the current model's seasonal misses. | Review those months; region/month modelling remains a later-version item after the tested variants failed. |
| 6 | Isolated stockouts show no lasting demand loss beyond the lost units. | 514 isolated episodes vs 3,422 placebos: during +0.7% vs −0.4%; next month +10% includes delayed backorders; months 2–7 no lasting difference. | Value safety stock by the units lost; no observed permanent demand penalty to add. |
| 7 | Every unrecoverable row belongs to one closed ERP incident. | 380 rows, Latin America Aftermarket 81–83/month and Export 44–45/month, March–May 2023. | Keep missing, never zero; do not forecast a recurring dip. Evidence on Data health. |
| 8 | Added customer capacity shows up immediately. | One event: Helios India second line, September 2025; +33% in the first month, 1.26× over 14 months since. | Re-baseline at once; no ramp. |
| 9 | Reconstruction double-counts some backorders. | File identity balances in all 5,830 rows. Backorders in 1,070 listed months are followed by unlisted months; the lesser of backorder and next-month shipments totals 13,321 units = 13.3k = 0.11% of reconstructed demand. | Subtract that carry-over in a later model version. Current forecast/backtest truth is unchanged. Evidence on Stockouts. |
| 10 | The remaining error is hard to predict. | Current v2: perfect series totals would cut WAPE 27.18% → 24.18%, not remove half the error. Typical month 23% off normal; next-month correlation +0.02. Hindsight yardstick 26.6%; matched-row forecast v1 27.1%, v2 27.0%. Earlier tuning experiments found level-error correlations below 0.11 and random cycle switches. | Use P10–P90 ranges and review exceptions; keep accuracy claims modest. |

The dashboard presents these with v1's ordering cycles, regional holidays, EV adoption and macro/noise
evidence in four chapters: **Orders are not demand / Customers change suddenly / The calendar and the
market / What is left**. No pages were added. Data health holds ERP rows; Stockouts holds the backorder
accounting and loss breakdowns.

Model to-do for a later version (not applied): region/month seasonality; earlier lost-account action for
monthly buyers; backorder correction in the truth. The v2 model phase is closed.

## Additional exploratory findings

These explain investigations that did not become separate dashboard findings. Canonical planning claims
and recomputed figures are in the ranked table above.

1. **OEMs dip every December and catch up in January.** Direct OEM: Dec −0.08..−0.19, Jan +0.07..+0.18 in
   every year 2021-2025; Export similar; distributors do not dip.
2. **The Red Sea disruption is visible exactly where the calendar says.** Export / other-channel ratio in
   Jan-Feb 2024: Europe 0.61 / 0.61, MEA 0.70 / 0.65, then March 1.23 / 1.39 (partial catch-up); Asia
   Pacific, India, Latin America and North America unaffected.
3. **Record_ID is a row counter over each series' months.** IDs are consecutive per SKU × Region block
   (SKU, then region in a fixed order) from the series' first month, with no exception across 3,083 series:
   ID − first ID of the block = months since the series started. So every row's SKU, region and month can
   be checked from its ID alone: all 940 regions inferred from SKU + customer agree with the ID; 2 rows
   cleaning dropped for a missing region are recoverable; 958 gaps inside series and 26 one-ID gaps
   between blocks are deleted rows (the latter = a series' first or last month deleted).
4. **MEA ramped up within a year, then kept growing.** MEA volume relative to the same SKUs elsewhere:
   0.17 (2022 Q1), 0.29, 0.43, 0.51, 0.57 (2023 Q1), then 0.51-0.61 through 2026. The entry ramp
   (−1.25 log in months 0-2, ≈0 by month 12) is shorter than an SKU launch ramp (−1.39 → −0.04 by month 18).
   v1 under-forecast MEA by 43% (2022-10 origin), 24% (2023-10) and 10% (2024-10).
5. **An SKU's demand moves on a path shared by its regions; a series' own deviation is noise.** Monthly
   buyers, 2021+: autocorrelation of the SKU path (mean over regions) 0.52 / 0.34 / 0.19 / 0.05 at lags
   1 / 6 / 12 / 18 months; of the series' own residual 0.10 / 0.03 / 0.02 / −0.02.
6. **EV response saturates.** Per index point of EV adoption, EV-SKU demand rose 0.073 log in 2021-23 but
   0.032 in 2024-26; the index itself is nearly flat from 2025 (88.7 → 92.7).
