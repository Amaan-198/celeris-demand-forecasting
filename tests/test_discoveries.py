"""The evidence behind *What the data hides* (celeris/analysis/discoveries.py) and the findings built
on it, on small synthetic series where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from celeris.analysis import cleaning_examples as CE
from celeris.analysis import discoveries as X
from celeris.analysis import findings as FD
from celeris.data import panel as P
from celeris.planning.window import Window

MONTHS = [str(p) for p in pd.period_range("2019-01", "2026-10", freq="M")]


def _panel(series: dict[tuple[str, str], list[float]], regime: str = "M", on=None) -> pd.DataFrame:
    rows = []
    for (sku, region), ys in series.items():
        for i, (m, y) in enumerate(zip(MONTHS, ys)):
            rows.append(
                dict(
                    SKU_ID=sku,
                    Region=region,
                    t=int(P.month_index([m])[0]),
                    Date=m,
                    y=y,
                    Requested_Units=np.nan,
                    stockout=False,
                    regime=regime,
                    on=True if on is None else on(i),
                )
            )
    return pd.DataFrame(rows)


def test_order_lumps_measure_months_of_demand():
    # 10 units of demand a month: a quarterly buyer orders 30 every third month, a monthly buyer 10
    q = [30.0 if i % 3 == 0 else 0.0 for i in range(len(MONTHS))]
    m = [10.0] * len(MONTHS)
    summary, hist = X.order_lumps(_panel({("A", "R"): q, ("B", "R"): m}), since="2019-01", min_level=1)
    med = summary.set_index("gap")["median"]
    assert med[3] == pytest.approx(3.0, rel=0.05)
    assert med[1] == pytest.approx(1.0)
    assert set(hist["gap"]) == {1, 3}
    width = hist["x"].diff().dropna().iloc[0]
    assert (hist.groupby("gap")["density"].sum() * width).round(6).eq(1).all()


def test_calendar_index_finds_a_recurring_shutdown_month():
    ys = [50.0 if m.endswith("-08") else 100.0 for m in MONTHS]
    h = pd.DataFrame({"Date": MONTHS, "Region": "Europe", "value": ys})
    cal = X.calendar_index(h)
    aug = cal[cal["month"] == 8]["index"]
    assert aug.between(0.45, 0.55).all()
    deep = X.deepest_months(cal)
    assert int(deep.iloc[0]["month"]) == 8 and deep.iloc[0]["index"] == pytest.approx(0.5)


def test_calendar_index_ignores_missing_rows():
    # a month where half the series have no row is not a dip: the average per reporting series is used
    h = pd.DataFrame(
        [dict(Date=m, Region="R", value=100.0, s=k) for m in MONTHS for k in range(2) if not (m == "2023-04" and k)]
    )
    cal = X.calendar_index(h[["Date", "Region", "value"]])
    assert cal.set_index("Date").at["2023-04", "index"] == pytest.approx(1.0)


def test_winters_compare_the_same_series_and_spot_a_prebuy():
    def ys(spike: bool):
        return [120.0 if spike and m == "2022-12" else 80.0 if spike and m == "2023-01" else 100.0 for m in MONTHS]

    p = _panel({("A", "R"): ys(True), ("B", "R"): ys(True)})
    # a series that starts in January (a new region) must not make January look like a dip
    late = _panel({("C", "R"): [np.nan if m < "2023-01" else 5.0 for m in MONTHS]})
    fc = pd.DataFrame(columns=["SKU_ID", "Region", "Date", "P50", "regime"])
    w = X.winters(pd.concat([p, late]), fc, {2022: 5.0, 2023: 9.0})
    row = w.set_index("year")
    assert row.at[2023, "dec"] == pytest.approx(1.2) and row.at[2023, "jan"] == pytest.approx(0.8)
    assert row.at[2022, "dec"] == pytest.approx(1.0) and row.at[2022, "jan"] == pytest.approx(1.0)
    assert not w["forecast"].any()


def test_month_to_month_noise_is_uncorrelated():
    rng = np.random.default_rng(1)
    series = {(f"S{k}", "R"): list(100 * np.exp(rng.normal(0, 0.3, len(MONTHS)))) for k in range(40)}
    p = _panel(series)
    lat = p[["SKU_ID", "Region", "t"]].assign(shut=False)
    pairs, stats = X.month_to_month(p, lat, since="2019-01", sample=100)
    assert len(pairs) == 100
    assert abs(stats["corr"]) < 0.05  # pure noise: no correlation (the two measures share no data)
    assert stats["sd"] == pytest.approx(0.33, abs=0.05)  # noise plus the error of a six-month median
    assert (pairs["r"] != 0).mean() > 0.99  # the month itself is not part of its own baseline
    # lognormal noise of 0.3: a typical month is ~20 % off its level; a hindsight level forecast misses ~25 %
    assert stats["median_abs_pct"] == pytest.approx(0.2, abs=0.04)
    assert stats["level_wape"] == pytest.approx(0.25, abs=0.04)
    # matched comparison: a forecast equal to the hindsight level scores exactly the yardstick, on the same rows
    lvl_rows = p.assign(truth=p["y"], pred=100.0)[["SKU_ID", "Region", "t", "truth", "pred"]]
    _, s2 = X.month_to_month(p, lat, since="2019-01", rows=lvl_rows)
    assert 0 < s2["bench_n"] <= len(p)
    assert s2["forecast_wape"] == pytest.approx(0.24, abs=0.04)  # the true level beats the noisy 12-month median
    assert s2["bench_wape"] > s2["forecast_wape"]


def test_month_to_month_sees_persistence():
    # demand that drifts (each month carries most of the last one's surprise) must show a positive link
    rng = np.random.default_rng(2)
    series = {}
    for k in range(40):
        e, x = rng.normal(0, 0.3, len(MONTHS)), np.zeros(len(MONTHS))
        for i in range(1, len(MONTHS)):
            x[i] = 0.7 * x[i - 1] + e[i]
        series[(f"S{k}", "R")] = list(100 * np.exp(x))
    p = _panel(series)
    _, stats = X.month_to_month(p, p[["SKU_ID", "Region", "t"]].assign(shut=False), since="2019-01")
    assert stats["corr"] > 0.2


def test_zero_month_causes():
    ys = [0.0 if i % 2 else 10.0 for i in range(len(MONTHS))]
    p = _panel({("A", "R"): ys}, regime="B0", on=lambda i: i % 2 == 0)
    p.loc[(p["Date"] == "2024-09"), "y"] = 0.0  # an on-cycle zero in a shutdown month
    p.loc[(p["Date"] >= "2026-01") & ~p["Date"].isin(["2026-01"]), "y"] = 0.0
    lat = p[["SKU_ID", "Region", "t"]].assign(shut=p["Date"].eq("2024-09"))
    reg = pd.DataFrame({"type": ["lost_account"], "SKU_ID": ["A"], "Region": ["R"], "Date_From": ["2026-01"]})
    z = X.zero_month_causes(p, lat, reg).set_index("Date")["cause"]
    assert z["2024-09"] == "plant shutdown"
    assert z["2025-02"] == "off-cycle month"
    assert z["2026-03"] == "lost account"
    assert set(z) <= set(X.ZERO_CAUSES)


def test_unstable_pair_picks_the_clearest_reversal():
    st = pd.DataFrame(
        {
            "Product_Family": ["F1", "F1", "F2", "F2"],
            "indicator": ["PMI", "PMI", "PMI", "PMI"],
            "period": ["a", "b", "a", "b"],
            "corr": [0.8, -0.5, 0.9, 0.85],
            "lag": [0, 0, 1, 1],
        }
    )
    assert X.unstable_pair(st, ["PMI"]) == ("F1", "PMI")
    assert X.unstable_pair(st, ["Other"]) is None


def test_holiday_helpers():
    ev = pd.DataFrame(
        {
            "Event_Type": ["Holiday"] * 3 + ["Holiday"],
            "Scope_Type": ["Region"] * 4,
            "Scope_Value": ["MEA"] * 3 + ["Europe"],
            "Description": ["Ramadan"] * 3 + ["European summer plant shutdowns"],
            "Start_Date": ["2025-03-01", "2026-02-18", "2027-02-08", "2025-08"],
            "Start_Month": ["2025-03", "2026-02", "2027-02", "2025-08"],
            "End_Month": ["2025-03", "2026-03", "2027-03", "2025-08"],
        }
    )
    assert FD.moving_holidays(ev) == ["Ramadan"]
    assert FD.holiday_drift_days(ev, "Ramadan") == pytest.approx(-10.6, abs=0.5)
    assert FD.holiday_in_window(ev, "Ramadan", Window("2026-11", "2028-05")) == ["Feb–Mar 2027"]


def test_biggest_mover_ignores_a_single_category():
    h = pd.DataFrame({"Date": ["2026-01"] * 2, "Powertrain": ["EV", "ICE"], "Demand": [100.0, 100.0]})
    f = pd.DataFrame({"Date": ["2027-01"] * 2, "Powertrain": ["EV", "ICE"], "P50": [130.0, 90.0]})
    name, chg = FD.biggest_mover(h, f, ["Powertrain"])
    assert name == "EV parts" and chg == pytest.approx(0.3)
    assert FD.biggest_mover(h[:1], f[:1], ["Powertrain"]) is None


def test_as_delivered_puts_raw_values_back():
    clean = pd.DataFrame({"Date": ["2024-01", "2024-02", "2024-03", "2024-04"], "Units_Sold": [10, 12, 11, 9]})
    raw = pd.DataFrame({"Date": ["2024-02", "2024-03", "2024-04"], "raw": ["120", "-11", "(blank)"]})
    d = CE.as_delivered(clean, raw)
    assert d.tolist()[:3] == [10.0, 120.0, -11.0] and np.isnan(d.iloc[3])
