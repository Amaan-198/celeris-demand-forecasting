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
| 2026-11-20 | 7cc7032 | 0.2719 | −4.0% | 0.7 × structural + 0.3 × global LightGBM (current) |

Checklist before the final upload: make the repository accessible to the judges, attach the
source code, add the demo video link, paste the run instructions from README §1.
