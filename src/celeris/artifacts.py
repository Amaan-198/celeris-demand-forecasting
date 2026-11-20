"""Registry of every file the pipeline reads or writes.

One name per artifact, used by the pipeline stages *and* the dashboard, so a path or format
changes in exactly one place:

    from celeris import artifacts as A
    A.load("forecast_detailed")          # DataFrame
    A.save("submission", df)
    A.path("panel")

``python -m celeris.pipeline status`` lists them with their age and the stage that writes them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config as C


@dataclass(frozen=True)
class Artifact:
    name: str
    rel: str  # path relative to the repository root
    stage: str  # stage that writes it ("raw" = provided input)
    about: str

    @property
    def path(self) -> Path:
        return C.ROOT / self.rel


_ITEMS = [
    # provided inputs (location configurable via [paths].raw; see raw_path())
    Artifact("train_raw", "data/raw/train.csv", "raw", "ERP sales extract (uncleaned)"),
    Artifact("test_raw", "data/raw/test.csv", "raw", "rows to forecast"),
    Artifact("macro_raw", "data/raw/macro_indicators.csv", "raw", "macro indicators (uncleaned)"),
    Artifact("sku_raw", "data/raw/sku_master.csv", "raw", "product master"),
    Artifact("events_raw", "data/raw/events_calendar.csv", "raw", "business events"),
    Artifact("stockouts_raw", "data/raw/inventory_stockouts.csv", "raw", "recorded stockouts"),
    # clean
    Artifact("train_clean", "data/processed/train_clean.parquet", "clean", "one row per month x SKU x region"),
    Artifact("sku_master", "data/processed/sku_master.parquet", "clean", "clean product master"),
    Artifact("macro_clean", "data/processed/macro_clean.parquet", "clean", "clean macro indicators"),
    Artifact("stockouts_clean", "data/processed/stockouts_clean.parquet", "clean", "clean stockouts"),
    Artifact("events", "data/processed/events.parquet", "clean", "parsed events calendar"),
    Artifact("dq_report", "reports/data_quality.json", "clean", "machine-readable data-quality report"),
    # panel
    Artifact("panel", "data/interim/panel.parquet", "panel", "series x month grid with ordering cycles"),
    # anomalies
    Artifact("anomaly_register", "outputs/anomalies/anomaly_register.csv", "anomalies", "errors vs real events"),
    Artifact("latent_demand", "outputs/anomalies/latent_demand.parquet", "anomalies", "de-lumped monthly demand"),
    # insights
    Artifact("feature_table", "outputs/insights/feature_table.parquet", "insights", "calendar, lags, rolling stats"),
    Artifact("intermittency", "outputs/insights/intermittency.csv", "insights", "ADI, CV2, SBC class per series"),
    Artifact("family_index", "outputs/insights/family_index.csv", "insights", "monthly demand index per family"),
    Artifact("leadlag", "outputs/insights/leadlag.csv", "insights", "macro lead/lag, year over year"),
    Artifact("leadlag_mom", "outputs/insights/leadlag_mom.csv", "insights", "macro lead/lag, month over month"),
    Artifact("leadlag_stability", "outputs/insights/leadlag_stability.csv", "insights", "best lag by period"),
    Artifact("ev_shift", "outputs/insights/ev_shift.csv", "insights", "demand by powertrain per year"),
    Artifact("ev_index", "outputs/insights/ev_index.csv", "insights", "EV/ICE demand vs EV adoption"),
    Artifact("elasticities", "outputs/insights/elasticities.json", "insights", "what-if sensitivities"),
    # backtest
    Artifact("backtest_rows", "outputs/backtest/rows.parquet", "backtest", "forecasts vs actuals, all models"),
    Artifact("backtest_metrics", "outputs/backtest/metrics.json", "backtest", "WAPE / bias per model"),
    # forecast
    Artifact("submission", "outputs/submissions/submission.csv", "forecast", "competition submission"),
    Artifact(
        "forecast_detailed",
        "outputs/forecasts/forecast_detailed.csv",
        "forecast",
        "P10/P50/P90, revenue, explanation flags",
    ),
    Artifact("model_card", "outputs/forecasts/model_card.json", "forecast", "fitted effects and settings"),
]
REGISTRY: dict[str, Artifact] = {a.name: a for a in _ITEMS}
EXPERIMENTS = C.ROOT / "outputs" / "experiments"


def get(name: str) -> Artifact:
    if name not in REGISTRY:
        raise KeyError(f"unknown artifact '{name}'. Known: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def path(name: str) -> Path:
    return get(name).path


def raw_path(name: str, raw_dir: Path | None = None) -> Path:
    """Path of a provided input, honouring a configured raw-data folder."""
    a = get(name)
    return (raw_dir / Path(a.rel).name) if raw_dir else a.path


def exists(name: str) -> bool:
    return path(name).exists()


def load(name: str, **kw):
    p = path(name)
    if not p.exists():
        raise FileNotFoundError(
            f"{name} not found at {p.relative_to(C.ROOT)} - run the "
            f"'{get(name).stage}' stage first (python -m celeris.pipeline {get(name).stage})"
        )
    if p.suffix == ".parquet":
        return pd.read_parquet(p, **kw)
    if p.suffix == ".csv":
        return pd.read_csv(p, **kw)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    raise ValueError(p)


def save(name: str, obj) -> Path:
    p = path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".parquet":
        obj.to_parquet(p, index=False)
    elif p.suffix == ".csv":
        obj.to_csv(p, index=False)
    elif p.suffix == ".json":
        p.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    else:
        raise ValueError(p)
    return p


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)
