"""One-command pipeline: ``python -m celeris.pipeline [stage ...]``."""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import clean as cl
from . import config as C
from . import panel as P
from . import structural as S
from .drivers import DriverConfig


def read_raw(name: str) -> pd.DataFrame:
    return pd.read_csv(C.RAW / name, dtype=str if name == "train.csv" else None)


def stage_clean() -> None:
    log = cl.DQLog()
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.REPORTS.mkdir(parents=True, exist_ok=True)

    sku = cl.clean_sku_master(read_raw("sku_master.csv"), log)
    train = cl.clean_train(read_raw("train.csv"), sku, log)
    macro = cl.clean_macro(read_raw("macro_indicators.csv"), log)
    stock = cl.clean_stockouts(read_raw("inventory_stockouts.csv"), log)
    events = cl.clean_events(read_raw("events_calendar.csv"))

    train.to_parquet(C.PROCESSED / "train_clean.parquet", index=False)
    sku.to_parquet(C.PROCESSED / "sku_master.parquet", index=False)
    macro.to_parquet(C.PROCESSED / "macro_clean.parquet", index=False)
    stock.to_parquet(C.PROCESSED / "stockouts_clean.parquet", index=False)
    events.to_parquet(C.PROCESSED / "events.parquet", index=False)

    dq = log.frame()
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {"raw_train_rows": int(len(read_raw("train.csv"))),
                    "clean_train_rows": int(len(train)),
                    "series": int(train.groupby(["SKU_ID", "Region"]).ngroups)},
        "issues": dq.to_dict(orient="records"),
    }
    (C.REPORTS / "data_quality.json").write_text(json.dumps(report, indent=2))
    print(dq.to_string(index=False))


def stage_panel() -> None:
    tr = pd.read_parquet(C.PROCESSED / "train_clean.parquet")
    sku = pd.read_parquet(C.PROCESSED / "sku_master.parquet")
    st = pd.read_parquet(C.PROCESSED / "stockouts_clean.parquet")
    C.INTERIM.mkdir(parents=True, exist_ok=True)
    P.build_panel(tr, sku, st).to_parquet(C.INTERIM / "panel.parquet", index=False)


def stage_forecast() -> None:
    panel = pd.read_parquet(C.INTERIM / "panel.parquet")
    macro = pd.read_parquet(C.PROCESSED / "macro_clean.parquet")
    sku = pd.read_parquet(C.PROCESSED / "sku_master.parquet").set_index("SKU_ID")
    test = pd.read_csv(C.RAW / "test.csv")
    keys = test[["SKU_ID", "Region", "Date"]].copy()
    keys["t"] = P.month_index(keys["Date"])
    fn = S.make_forecaster(S.Params(), DriverConfig(macro=False), macro)
    pred = fn(panel, keys)
    # lifecycle: no sales after EOL (TODO: launches via Replaces_SKU)
    eol = keys["SKU_ID"].map(sku["EOL_Date"])
    pred[(eol.notna() & (keys["Date"] > eol)).to_numpy()] = 0
    sub = keys[["Date", "SKU_ID", "Region"]].assign(
        Units_Sold_Forecast=pd.Series(pred).clip(lower=0).round().astype(int).to_numpy())
    out = C.OUTPUTS / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / "submission.csv", index=False)
    print(sub["Units_Sold_Forecast"].describe())


STAGES = {"clean": stage_clean, "panel": stage_panel, "forecast": stage_forecast}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    for s in ap.parse_args().stages:
        t = time.time()
        print(f"== {s}")
        STAGES[s]()
        print(f"== {s} done in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
