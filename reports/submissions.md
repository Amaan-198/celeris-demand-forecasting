# Submission log

There is no leaderboard in Phase 2: the HackerEarth form is judged after the deadline
(2026-11-29 23:59 IST) and the last version counts. The rolling-origin backtest is the
only accuracy signal, so each forecast version is logged with its backtest score.

## Forecast versions (`outputs/submissions/submission.csv`)

| Date | Commit | Backtest WAPE | Bias | Method |
|---|---|---|---|---|
| 2026-11-20 | 7cc7032 | 0.2719 | −4.0% | 0.7 × structural + 0.3 × global LightGBM |
| 2026-11-24 | 3ebe421 | 0.2720 | −3.8% | same, structural pre-buys only for increases ≥ 6 % (`drivers.prebuy_min_pct`), phase-out constrained to fall (`structural.fade_monotone`); total 2,732,887 units (+621), 6,275 of 58,219 rows changed (v1 submitted) |
| 2026-11-29 | (v2, uncommitted) | 0.2718 | −3.5% | **v2**: same, plus market-entry ramp (`structural.entry_ramp`); locked origin 2025-10 0.2580 (v1 0.2578); total 2,735,620 units (+2,733), 1,889 rows changed (current). Details: `reports/v2_model_log.md` |
