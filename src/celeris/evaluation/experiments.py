"""Experiment log: every tagged backtest is stored with its settings so runs stay comparable.

    python -m celeris.pipeline backtest --models structural --set structural.half_life=10 --tag hl10
    python -m celeris.pipeline leaderboard

Each run writes ``outputs/experiments/<time>_<tag>/`` (settings.toml, metrics.json, rows.parquet)
and appends one line per model to ``outputs/experiments/runs.csv``.
"""

from __future__ import annotations

import json
import subprocess
import time

import pandas as pd

from .. import artifacts as A
from .. import config as C


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=C.ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - logging must never break a run
        return ""


def record(tag: str, settings, rows: pd.DataFrame, metrics: dict) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = A.EXPERIMENTS / f"{stamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "settings.toml").write_text(
        "# overrides: " + " ".join(settings.overrides) + "\n" + settings.snapshot(), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows.to_parquet(run_dir / "rows.parquet", index=False)
    log = A.EXPERIMENTS / "runs.csv"
    lines = pd.DataFrame(
        [
            {
                "time": stamp,
                "tag": tag,
                "commit": _git_commit(),
                "model": m,
                "wape": round(v["wape"], 5),
                "bias": round(v["bias"], 5),
                "rows": v["rows"],
                "overrides": " ".join(settings.overrides),
                "dir": run_dir.name,
            }
            for m, v in metrics["models"].items()
        ]
    )
    lines.to_csv(log, mode="a", header=not log.exists(), index=False)
    return run_dir.name


def leaderboard() -> pd.DataFrame:
    log = A.EXPERIMENTS / "runs.csv"
    if not log.exists():
        return pd.DataFrame()
    return pd.read_csv(log).sort_values("wape")
