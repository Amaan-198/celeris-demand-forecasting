import numpy as np
import pandas as pd
import pytest

from celeris.evaluation.intervals import aggregate_band
from celeris.planning import exceptions as EX
from celeris.planning import procurement as PR
from celeris.planning import scenarios as SC
from celeris.planning.window import Window

W = Window("2026-11", "2028-05")
MONTHS = [str(p) for p in pd.period_range("2026-11", "2028-05", freq="M")]


def test_window_periods():
    assert W.months == 19
    assert W.last_actual == "2026-10"
    assert W.recent(12) == ("2025-11", "2026-10")
    assert W.shift(2) == "2027-01" and W.label() == "Nov 2026"


def _forecast(series: dict, **flags) -> pd.DataFrame:
    rows = []
    for (sku, region), level in series.items():
        for m in MONTHS:
            rows.append(
                dict(
                    Date=m,
                    SKU_ID=sku,
                    Region=region,
                    P50=level,
                    Customer_Name="C",
                    Sales_Channel="Direct OEM",
                    Product_Family="F",
                    Powertrain="Universal",
                    Revenue_Forecast_USD=level * 10.0,
                    lost_account=flags.get("lost") == sku,
                    new_series=False,
                    after_eol=False,
                    customer_event=False,
                )
            )
    return pd.DataFrame(rows)


def _history(series: dict) -> pd.DataFrame:
    months = [str(p) for p in pd.period_range("2025-11", "2026-10", freq="M")]
    return pd.DataFrame([dict(Date=m, SKU_ID=s, Region=r, Demand=v) for (s, r), v in series.items() for m in months])


def test_exceptions_flag_moves_and_lost_accounts():
    hist = _history({("A", "Europe"): 10.0, ("B", "Europe"): 10.0, ("C", "Europe"): 10.0})
    fc = _forecast({("A", "Europe"): 20.0, ("B", "Europe"): 0.0, ("C", "Europe"): 10.5}, lost="B")
    reg = pd.DataFrame(
        {
            "type": ["one_off_order", "one_off_order"],
            "Date_From": ["2026-03", "2024-01"],
            "SKU_ID": ["C", "A"],
            "Region": ["Europe", "Europe"],
        }
    )
    table, ex = EX.exception_list(hist, fc, reg, W)
    assert table.loc[("A", "Europe"), EX.UP]
    assert table.loc[("B", "Europe"), EX.LOST] and not table.loc[("B", "Europe"), EX.DOWN]
    assert table.loc[("C", "Europe"), EX.ONE_OFF]  # 2026-03 is within 12 months
    assert not table.loc[("A", "Europe"), EX.ONE_OFF]  # 2024-01 is not
    assert table.loc[("A", "Europe"), "at_stake"] == pytest.approx(19 * 10.0)
    assert list(ex.index.get_level_values(0))[0] in {"A", "B"}  # largest units at stake first


def test_procurement_plan_releases_ahead_and_scales_by_size():
    rng = np.random.default_rng(0)
    bt = pd.DataFrame(
        {"origin": "2025-10", "Date": np.repeat(MONTHS, 50), "SKU_ID": np.tile([f"S{i}" for i in range(50)], 19)}
    )
    bt["pred"] = rng.uniform(1, 500, len(bt))
    bt["truth"] = bt["pred"] * rng.lognormal(0, 0.3, len(bt))
    q = PR.ratio_quantiles(bt)
    assert (q[0.95] >= q[0.5]).all()
    fc = _forecast({("A", "Europe"): 100.0, ("Z", "Europe"): 0.1})
    p = PR.plan(fc, q, 0.9, lead=2)
    a = p[p["SKU_ID"] == "A"].iloc[0]
    assert a["release"] == "2026-09" and a["plan"] > a["P50"]
    assert (p.loc[p["SKU_ID"] == "Z", "plan"] == 0).all()  # nothing planned for ~zero demand
    assert "larger" in PR.multiplier_text(q, 0.9)


def test_indicator_shock_respects_lag_and_weak_links():
    fc = _forecast({("A", "Europe"): 100.0})
    el = {"F": {"PMI": {"lag": 2, "corr": 0.8, "slope": 2.0}}}
    eff = SC.indicator_log_effect(fc, el, "PMI", -5.0, 50.0, "2026-11")
    assert (eff[:2] == 0).all() and eff[2] == pytest.approx(2.0 * np.log(45 / 50))
    weak = {"F": {"PMI": {"lag": 0, "corr": 0.1, "slope": 2.0}}}
    assert (SC.indicator_log_effect(fc, weak, "PMI", -5.0, 50.0, "2026-11") == 0).all()
    lvl = SC.indicator_log_effect(
        fc,
        {"F": {"Auto_Production_YoY_Pct": {"lag": 0, "corr": 0.5, "slope": 0.01}}},
        "Auto_Production_YoY_Pct",
        -3.0,
        2.0,
        "2026-11",
    )
    assert lvl[0] == pytest.approx(-0.03)  # growth rates shift by the difference
    wrong = {"F": {"ISM_Manufacturing_PMI": {"lag": 0, "corr": -0.5, "slope": -0.8}}}
    assert (SC.indicator_log_effect(fc, wrong, "ISM_Manufacturing_PMI", -3.0, 50.0, "2026-11") == 0).all()
    assert SC.implausible(wrong, "ISM_Manufacturing_PMI") == ["F"]


def test_price_decision_moves_only_the_prebuy_months():
    fc = _forecast({("A", "Europe"): 100.0})
    pb = {"Nov": 0.01, "Dec": 0.02, "Jan": -0.03, "Feb": -0.01}
    eff = pd.Series(SC.price_log_effect(fc, pb, 6.0, 4.0, "2028-01"), index=fc["Date"])
    assert eff["2027-12"] == pytest.approx(0.04) and eff["2028-01"] == pytest.approx(-0.06)
    assert eff.drop(["2027-11", "2027-12", "2028-01", "2028-02"]).eq(0).all()
    # with the model's threshold, increases below it trigger no pre-buying at all
    small = SC.price_log_effect(fc, pb, 5.0, 4.0, "2028-01", min_pct=6.0)
    assert (small == 0).all()
    big = pd.Series(SC.price_log_effect(fc, pb, 9.0, 4.0, "2028-01", min_pct=6.0), index=fc["Date"])
    assert big["2028-01"] == pytest.approx(-0.27)  # 9 points of pre-buying against none


def test_aggregate_band_uses_backtest_errors_of_the_aggregate():
    bt = pd.DataFrame(
        {
            "origin": np.repeat(["a", "b"], 10),
            "Date": list(range(10)) * 2,
            "truth": np.linspace(80, 120, 20),
            "pred": 100.0,
        }
    )
    out = aggregate_band(bt, pd.DataFrame({"Date": [0], "P50": [200.0]}))
    assert out["band_method"].iloc[0] == "aggregate backtest errors"
    assert out["P10"].iloc[0] < 200 < out["P90"].iloc[0]
    few = aggregate_band(bt.head(3), pd.DataFrame({"Date": [0], "P50": [200.0], "P10": [1.0], "P90": [2.0]}))
    assert few["band_method"].iloc[0] == "sum of row quantiles"
