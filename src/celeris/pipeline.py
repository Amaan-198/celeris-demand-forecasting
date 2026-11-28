"""One-command pipeline.

    python -m celeris.pipeline                         # all stages, default settings
    python -m celeris.pipeline backtest forecast       # selected stages
    python -m celeris.pipeline status                  # what exists, how old, which stage writes it
    python -m celeris.pipeline backtest --models structural --set structural.half_life=10 --tag hl10
    python -m celeris.pipeline leaderboard             # compare tagged experiments

Stages declare what they read and write (names from ``artifacts.py``); a stage refuses to run
when an input is missing and says which stage produces it. Settings come from
``configs/default.toml`` (``--config`` for another file, ``--set key=value`` to override).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import artifacts as A
from . import reporting as R
from . import settings as SETTINGS
from .analysis import anomalies as AN
from .analysis import insights as IN
from .context import Context
from .data import clean as cl
from .data import panel as P
from .evaluation import backtest as B
from .evaluation import experiments as EXP
from .evaluation.intervals import IntervalModel
from .models import structural as S
from .models.registry import build

RAW = ["train_raw", "test_raw", "macro_raw", "sku_raw", "events_raw", "stockouts_raw"]


@dataclass
class Stage:
    name: str
    run: Callable
    inputs: list[str]
    outputs: list[str]
    about: str


# --------------------------------------------------------------------------- stages
def stage_clean(s: SETTINGS.Settings, args) -> None:
    read = lambda n: pd.read_csv(A.raw_path(n, s.raw_dir), dtype=str if n == "train_raw" else None)  # noqa: E731
    log = cl.DQLog()
    raw_train = read("train_raw")
    sku = cl.clean_sku_master(read("sku_raw"), log)
    train = cl.clean_train(raw_train, sku, log)
    A.save("sku_master", sku)
    A.save("train_clean", train)
    A.save("macro_clean", cl.clean_macro(read("macro_raw"), log))
    A.save("stockouts_clean", cl.clean_stockouts(read("stockouts_raw"), log))
    A.save("events", cl.clean_events(read("events_raw")))
    dq = log.frame()
    A.save(
        "dq_report",
        {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": {
                "raw_train_rows": int(len(raw_train)),
                "clean_train_rows": int(len(train)),
                "series": int(train.groupby(["SKU_ID", "Region"]).ngroups),
            },
            "issues": dq.to_dict(orient="records"),
        },
    )
    print(dq.to_string(index=False))


def stage_panel(s, args) -> None:
    A.save(
        "panel",
        P.build_panel(
            A.load("train_clean"),
            A.load("sku_master"),
            A.load("stockouts_clean"),
            end=s.raw["backtest"].get("train_end", "2026-10"),
        ),
    )


def stage_anomalies(s, args) -> None:
    panel, prm = A.load("panel"), s.structural_params()
    cal = S.calendars(panel, prm)
    latent = S.delump(panel, cal, prm.carry)
    reg = AN.build_register(
        A.load("train_clean"),
        panel,
        cal,
        latent,
        A.load("sku_master").set_index("SKU_ID"),
        A.load("events"),
        A.load("dq_report")["issues"],
    )
    A.save("anomaly_register", reg)
    A.save("latent_demand", latent)
    print(
        reg.groupby(["category", "type"]).agg(entries=("anomaly_id", "size"), rows=("rows_affected", "sum")).to_string()
    )


def stage_insights(s, args) -> None:
    res = IN.build(A.load("panel"), A.load("latent_demand"), A.load("macro_clean"), A.path("leadlag").parent)
    print("intermittency classes:", res["classes"])


def _loo_blend(res: pd.DataFrame, a: str, b: str, grid=np.arange(0, 0.61, 0.05)) -> dict:
    """Honest blend score: the weight on ``b`` is chosen on the other origins, scored on the held-out one."""
    if a not in res or b not in res:
        return {}
    # rows where the final model kept the structural forecast alone (known future events): the
    # same rule as the ensemble, so the honest score is for the model actually used
    known = pd.Series(
        np.isclose(res["pred"], res[a]) & ~np.isclose(res[a], res[b]) if "pred" in res else False, index=res.index
    )

    def blend(d, w):
        return np.where(known.loc[d.index], d[a], (1 - w) * d[a] + w * d[b])

    ys, fs, chosen = [], [], {}
    for o in res["origin"].unique():
        tr, te = res[res["origin"] != o], res[res["origin"] == o]
        w = grid[np.argmin([B.wape(tr.truth, blend(tr, w)) for w in grid])]
        chosen[o] = round(float(w), 2)
        ys.append(te.truth.to_numpy())
        fs.append(blend(te, w))
    y, f = np.concatenate(ys), np.concatenate(fs)
    return {"wape": B.wape(y, f), "bias": B.bias(y, f), "weight_on_" + b: chosen}


def stage_backtest(s, args) -> None:
    """Rolling-origin backtest. Default: the final model + benchmarks on all origins (including the
    locked one) -> outputs/backtest/. With --models / --tag it is an experiment on the tuning origins
    (scored only up to the locked origin); results go to outputs/experiments/ only. ``--final`` runs
    an experiment on the final origins instead (for the end-of-work comparison only)."""
    panel, ctx = A.load("panel"), Context.load()
    final = s.raw["forecast"]["model"]
    experiment = bool(args.tag or args.models)
    names = args.models or [final] + list(s.raw["backtest"]["benchmarks"])
    if experiment and not args.final:
        origins, truth_end = s.tuning_protocol()
    else:
        origins, truth_end = s.origins, None
    print(f"  origins {origins}" + (f", scored up to {truth_end}" if truth_end else ""))
    rows, metrics = None, {"origins": origins, "truth_end": truth_end, "horizon": s.horizon, "models": {}}
    for n in names:
        r = B.run(
            lambda: build(n, s), panel, ctx, origins, s.horizon, name=n, verbose=n == names[0], truth_end=truth_end
        )
        if rows is None:
            rows = r.drop(columns=["pred"])
        rows[f"pred_{n}"] = r["pred"].to_numpy()
        for c in r.columns:  # ensemble members, e.g. pred_structural
            if c.startswith("pred_") and c not in rows:
                rows[c] = r[c].to_numpy()
        metrics["models"][n] = B.metrics(r)
    for c in rows.columns:
        if c.startswith("pred_") and c[5:] not in metrics["models"]:
            metrics["models"][c[5:]] = B.metrics(rows, c)
    rows["pred"] = rows[f"pred_{names[0]}"]
    metrics["blend_weight_chosen_out_of_sample"] = _loo_blend(rows, "pred_structural", "pred_lgbm")
    for m, v in sorted(metrics["models"].items(), key=lambda kv: kv[1]["wape"]):
        print(f"  {m:16s} WAPE {v['wape']:.4f}  bias {v['bias']:+.4f}")
    if args.tag or args.models:
        print("  experiment saved:", EXP.record(args.tag or "untagged", s, rows, metrics))
    else:
        A.save("backtest_rows", rows)
        A.save("backtest_metrics", metrics)


def stage_forecast(s, args) -> None:
    """Fit the final model on all history and forecast test.csv."""
    panel, ctx = A.load("panel"), Context.load()
    test = pd.read_csv(A.raw_path("test_raw", s.raw_dir))
    keys = test[["SKU_ID", "Region", "Date", "Customer_Name"]].copy()
    keys["t"] = P.month_index(keys["Date"])
    model = build(s.raw["forecast"]["model"], s).fit(panel, ctx)
    pred = np.clip(model.predict(keys), 0, None)

    sub = keys[["Date", "SKU_ID", "Region"]].assign(Units_Sold_Forecast=np.round(pred).astype(int))
    R.validate_submission(sub, test)
    A.save("submission", sub)

    bt = A.load("backtest_rows")
    last = bt["origin"].max()
    nb = s.section("intervals").get("n_bins", 5)
    coverage = {
        "fit_on": f"origins before {last}",
        "test_origin": last,
        **IntervalModel.fit(bt[bt["origin"] < last], nb).coverage(bt[bt["origin"] == last]),
    }
    intervals = IntervalModel.fit(bt, nb)
    A.save("forecast_detailed", R.detailed_forecast(test, keys, pred, model, intervals, ctx, A.load("train_clean")))
    A.save("model_card", R.model_card(model, intervals, coverage, s))
    print(sub["Units_Sold_Forecast"].describe().to_string())
    print("interval coverage (held-out origin):", {k: round(v, 3) for k, v in coverage.items() if isinstance(v, float)})


STAGES = [
    Stage(
        "clean",
        stage_clean,
        RAW,
        ["train_clean", "sku_master", "macro_clean", "stockouts_clean", "events", "dq_report"],
        "parse, standardise, de-duplicate, reconcile",
    ),
    Stage(
        "panel",
        stage_panel,
        ["train_clean", "sku_master", "stockouts_clean"],
        ["panel"],
        "series x month grid, ordering cycles",
    ),
    Stage(
        "anomalies",
        stage_anomalies,
        ["panel", "train_clean", "sku_master", "events", "dq_report"],
        ["anomaly_register", "latent_demand"],
        "errors vs real events, de-lumped demand",
    ),
    Stage(
        "insights",
        stage_insights,
        ["panel", "latent_demand", "macro_clean"],
        ["feature_table", "intermittency", "leadlag", "leadlag_stability", "ev_index", "elasticities"],
        "features, intermittency, macro lead/lag, EV",
    ),
    Stage(
        "backtest",
        stage_backtest,
        ["panel", "sku_master", "events", "macro_clean"],
        ["backtest_rows", "backtest_metrics"],
        "rolling-origin evaluation of all models",
    ),
    Stage(
        "forecast",
        stage_forecast,
        ["panel", "sku_master", "events", "macro_clean", "train_clean", "backtest_rows", "test_raw"],
        ["submission", "forecast_detailed", "model_card"],
        "final forecast, intervals, model card",
    ),
]
BY_NAME = {st.name: st for st in STAGES}


def status() -> None:
    """Table of artifacts: exists, last written, stale (older than an input of its stage)."""
    mt = {n: (A.path(n).stat().st_mtime if A.exists(n) else None) for n in A.REGISTRY}
    print(f"{'artifact':20s} {'stage':10s} {'written':17s} state")
    for st in STAGES:
        newest_in = max((mt[i] for i in st.inputs if mt.get(i)), default=None)
        for o in st.outputs:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(mt[o])) if mt[o] else "-"
            state = "missing" if mt[o] is None else ("stale" if newest_in and mt[o] < newest_in else "ok")
            print(f"{o:20s} {st.name:10s} {when:17s} {state}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", help="stages to run (default: all), or 'status' / 'leaderboard'")
    ap.add_argument("--config", help="settings file (default configs/default.toml)")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting, e.g. --set structural.half_life=10 (repeatable)",
    )
    ap.add_argument("--models", type=lambda v: v.split(","), help="backtest only these models (experiment)")
    ap.add_argument("--tag", help="name for an experiment run (saved under outputs/experiments)")
    ap.add_argument(
        "--final",
        action="store_true",
        help="run an experiment on the final origins, including the locked one (end-of-work comparison only)",
    )
    args = ap.parse_args(argv)
    if args.stages == ["status"]:
        return status()
    if args.stages == ["leaderboard"]:
        print(EXP.leaderboard().to_string(index=False))
        return
    s = SETTINGS.load(args.config, args.overrides)
    names = args.stages or [st.name for st in STAGES]
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        ap.error(f"unknown stage(s) {unknown}; stages: {', '.join(BY_NAME)}, status, leaderboard")
    for n in names:
        st = BY_NAME[n]
        missing = [
            i
            for i in st.inputs
            if i not in RAW and not A.exists(i) and not any(i in BY_NAME[m].outputs for m in names[: names.index(n)])
        ]
        missing += [i for i in st.inputs if i in RAW and not A.raw_path(i, s.raw_dir).exists()]
        if missing:
            raise SystemExit(
                f"stage '{n}' needs {missing}; run: python -m celeris.pipeline "
                + " ".join(dict.fromkeys(A.get(m).stage for m in missing))
            )
        t = time.time()
        print(f"== {n}: {st.about}")
        st.run(s, args)
        print(f"== {n} done in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
