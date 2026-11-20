"""One-command pipeline: ``python -m celeris.pipeline [stage ...]``."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import anomalies as AN
from . import backtest as B
from . import baselines as BL
from . import clean as cl
from . import config as C
from . import panel as P
from . import structural as S
from .drivers import DriverConfig
from .intervals import IntervalModel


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


def _load_model_inputs():
    panel = pd.read_parquet(C.INTERIM / "panel.parquet")
    macro = pd.read_parquet(C.PROCESSED / "macro_clean.parquet")
    sku = pd.read_parquet(C.PROCESSED / "sku_master.parquet").set_index("SKU_ID")
    events = pd.read_parquet(C.PROCESSED / "events.parquet")
    return panel, macro, sku, events


def make_model(macro, events, sku, params: S.Params | None = None):
    return S.make_forecaster(params or S.Params(), DriverConfig(macro=False), macro, events, sku)


def _metrics(res: pd.DataFrame, col: str) -> dict:
    y, f = res["truth"].to_numpy(), res[col].to_numpy()
    out = {"wape": B.wape(y, f), "bias": B.bias(y, f), "rows": int(len(res))}
    out["by_origin"] = {o: {"wape": B.wape(d["truth"].values, d[col].values),
                            "bias": B.bias(d["truth"].values, d[col].values)}
                        for o, d in res.groupby("origin")}
    return out


def stage_anomalies() -> None:
    """Anomaly register (errors vs real events) -> outputs/anomalies/anomaly_register.csv."""
    panel, macro, sku, events = _load_model_inputs()
    train = pd.read_parquet(C.PROCESSED / "train_clean.parquet")
    prm = S.Params()
    cal = S.calendars(panel, prm)
    latent = S.delump(panel, cal, prm.carry)
    dq = json.loads((C.REPORTS / "data_quality.json").read_text())["issues"]
    reg = AN.build_register(train, panel, cal, latent, sku, events, dq)
    out = C.OUTPUTS / "anomalies"
    out.mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / "anomaly_register.csv", index=False)
    latent.to_parquet(out / "latent_demand.parquet", index=False)
    summ = reg.groupby(["category", "type"]).agg(entries=("anomaly_id", "size"),
                                                 rows=("rows_affected", "sum"))
    print(summ.to_string())


def stage_backtest() -> None:
    """Rolling-origin backtest of the model and baselines -> outputs/backtest/."""
    panel, macro, sku, events = _load_model_inputs()
    res = B.run(make_model(macro, events, sku), panel, name="structural")
    for name, fn in {"seasonal_naive": BL.seasonal_naive, "flat_mean_12": BL.flat_mean(12)}.items():
        res[f"pred_{name}"] = B.run(fn, panel, name=name, verbose=False)["pred"].to_numpy()
    out = C.OUTPUTS / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out / "rows.parquet", index=False)
    metrics = {"origins": B.ORIGINS, "horizon": B.HORIZON,
               "models": {"structural": _metrics(res, "pred"),
                          "seasonal_naive": _metrics(res, "pred_seasonal_naive"),
                          "flat_mean_12": _metrics(res, "pred_flat_mean_12")}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for m, v in metrics["models"].items():
        print(f"  {m:15s} WAPE {v['wape']:.4f}  bias {v['bias']:+.4f}")


def stage_forecast() -> None:
    """Final forecast for test.csv -> submission + detailed forecast with intervals."""
    panel, macro, sku, events = _load_model_inputs()
    test = pd.read_csv(C.RAW / "test.csv")
    keys = test[["SKU_ID", "Region", "Date", "Customer_Name"]].copy()
    keys["t"] = P.month_index(keys["Date"])
    fn = make_model(macro, events, sku)
    pred = np.clip(fn(panel, keys), 0, None)   # holidays, ramp/cold start, EOL, events

    sub = keys[["Date", "SKU_ID", "Region"]].assign(
        Units_Sold_Forecast=np.round(pred).astype(int))
    out = C.OUTPUTS / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / "submission.csv", index=False)

    # intervals from backtest errors (coverage checked out-of-sample on the last origin)
    bt = pd.read_parquet(C.OUTPUTS / "backtest" / "rows.parquet")
    last = bt["origin"].max()
    oos = IntervalModel.fit(bt[bt["origin"] < last]).coverage(bt[bt["origin"] == last])
    im = IntervalModel.fit(bt)
    iv = im.apply(pred)

    cal = fn.calendar
    k = pd.MultiIndex.from_frame(keys[["SKU_ID", "Region"]])
    det = test[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel",
                "Product_Family", "Business_Unit"]].copy()
    det["Powertrain"] = det["SKU_ID"].map(sku["Powertrain_Application"])
    det[["P10", "P50", "P90"]] = iv[["P10", "P50", "P90"]].round(1).to_numpy()
    det["Units_Sold_Forecast"] = sub["Units_Sold_Forecast"].to_numpy()
    det["regime"] = cal["regime"].reindex(k).fillna("new").to_numpy()
    det["lost_account"] = cal["lost"].reindex(k).fillna(False).astype(bool).to_numpy()
    det["new_series"] = ~k.isin(cal.index)
    eol = det["SKU_ID"].map(sku["EOL_Date"])
    det["after_eol"] = (eol.notna() & (det["Date"] > eol)).to_numpy()
    hol = fn.holidays
    det["holiday_effect"] = [float(np.exp(hol.log_effect(r, np.array([t]))[0]))
                             for r, t in zip(keys["Region"], keys["t"])]
    tw = fn.event_windows["temporary"]
    det["customer_event"] = [any(a <= t <= b for a, b in tw.get((c, r), []))
                             for c, r, t in zip(keys["Customer_Name"], keys["Region"], keys["t"])]
    fdir = C.OUTPUTS / "forecasts"
    fdir.mkdir(parents=True, exist_ok=True)
    det.to_csv(fdir / "forecast_detailed.csv", index=False)

    dm = fn.last_model
    card = {
        "season_log": dict(zip(range(1, 13), map(float, dm.season))),
        "prebuy_log_per_pct": dict(zip(["Nov", "Dec", "Jan", "Feb"], map(float, dm.prebuy))),
        "ev_coef_per_EVI_point": dm.ev_coef,
        "holiday_log_effects": dict(zip(hol.names, map(float, hol.beta))),
        "launch_ramp_log": list(map(float, fn.ramp)),
        "eol_fade_log": list(map(float, fn.fade)),
        "customer_event_factor_log": fn.event_factor,
        "intervals": im.table().to_dict(orient="records"),
        "interval_coverage_out_of_sample": {"fit_on": "origins < " + last, "test_origin": last, **oos},
    }
    (fdir / "model_card.json").write_text(json.dumps(card, indent=2, default=float))
    print(sub["Units_Sold_Forecast"].describe().to_string())
    print("interval coverage (out-of-sample):", {k_: round(v, 3) for k_, v in oos.items()})


STAGES = {"clean": stage_clean, "panel": stage_panel, "anomalies": stage_anomalies,
          "backtest": stage_backtest,
          "forecast": stage_forecast}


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
