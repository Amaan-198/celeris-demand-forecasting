# Submission log

There is no leaderboard in Phase 2: the HackerEarth form is judged after the deadline
(2026-11-29 23:59 IST) and the last version counts. The rolling-origin backtest is the
only accuracy signal, so each forecast version is logged with its backtest score.

## HackerEarth form

| Date | Change | Notes |
|---|---|---|
| 2026-11-20 | placeholder | description "a", no files; replace before the deadline |

## Forecast versions (`outputs/submissions/submission.csv`)

| Date | Commit | Backtest WAPE | Bias | Method |
|---|---|---|---|---|
| 2026-11-20 | 7cc7032 | 0.2719 | −4.0% | 0.7 × structural + 0.3 × global LightGBM |
| 2026-11-24 | uncommitted (on top of 8a6d53e) | 0.2720 | −3.8% | same, structural pre-buys only for increases ≥ 6 % (`drivers.prebuy_min_pct`), phase-out constrained to fall (`structural.fade_monotone`); total 2,732,887 units (+621), 6,275 of 58,219 rows changed (current) |

Checklist before the final upload: make the repository accessible to the judges, attach the
source code, add the demo video link, paste the run instructions from README §1.
