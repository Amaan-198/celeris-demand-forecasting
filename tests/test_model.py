import numpy as np
import pandas as pd
import pytest

from celeris.data import panel as P
from celeris.features import customer_events as CE
from celeris.features import holidays as H
from celeris.models import structural as S


def _events(rows):
    cols = [
        "Event_ID",
        "Start_Date",
        "End_Date",
        "Scope_Type",
        "Scope_Value",
        "Event_Type",
        "Description",
        "Start_Month",
        "End_Month",
    ]
    return pd.DataFrame(rows, columns=cols)


def test_on_mask_cycles():
    t = np.arange(6)
    assert P.on_mask("M", t).all()
    assert list(P.on_mask("B1", t)) == [False, True, False, True, False, True]
    assert list(P.on_mask("Q0", t)) == [True, False, False, True, False, False]
    assert list(P.on_mask("T2", t)) == [True, True, False, True, True, False]


def test_viterbi_finds_quarterly_phase_and_switch():
    y = np.array([0, 90, 0, 0, 90, 0, 0, 90, 0] + [30] * 12, dtype=float)
    path = np.array(P.STATES)[P.viterbi_regimes(0, y)]
    assert path[0] == "Q1" and path[-1] == "M"


def test_render_accumulates_lumps():
    t = np.arange(13, 19)  # origin 12 (2020-01, on-cycle for Q0)
    out = S.render(t, np.full(6, 10.0), "Q0", (), 0.3, 12, 10.0)
    assert list(out) == [0, 0, 30, 0, 0, 30]  # orders at t=15, 18 collect 3 months each


def test_render_holiday_factor_and_shutdown():
    t = np.arange(1, 13)
    out = S.render(t, np.full(12, 10.0), "M", (6,), 0.5, 0, 10.0, hfac=lambda tt: np.where(tt == 3, 0.5, 1.0))
    assert out[2] == 5.0  # holiday month: half demand
    assert out[5] == 0.0  # shutdown month (moy 6): no order
    assert out[6] == 10.0 + 0.5 * 10.0  # next order collects the carried share


def test_holiday_table_day_fractions():
    ev = _events(
        [
            [
                "E1",
                "2024-02-10",
                "2024-02-19",
                "Region",
                "Asia Pacific",
                "Holiday",
                "Lunar New Year holiday period",
                "2024-02",
                "2024-02",
            ],
            [
                "E2",
                "2024-08",
                "2024-08",
                "Region",
                "Europe",
                "Holiday",
                "European summer plant shutdowns",
                "2024-08",
                "2024-08",
            ],
        ]
    )
    tab = H.holiday_table(ev).set_index(["kind"])
    assert np.isclose(tab.loc["LNY", "frac"], 10 / 29)  # leap February
    assert tab.loc["EU_SUM", "frac"] == 1.0
    X = H.features(H.holiday_table(ev), np.array(["Europe", "Europe"]), P.month_index(["2024-08", "2024-09"]))
    # EU_SUM lag0 / lag1 columns
    k = H.KINDS.index("EU_SUM") * len(H.LAGS)
    assert list(X[:, k]) == [1.0, 0.0] and list(X[:, k + 1]) == [0.0, 1.0]


def test_customer_events_parse():
    ev = _events(
        [
            [
                "E1",
                "2027-07",
                "2027-08",
                "Customer",
                "Orion Driveline | North America",
                "Customer Event",
                "Planned retooling shutdown",
                "2027-07",
                "2027-08",
            ],
            [
                "E2",
                "2025-09",
                None,
                "Customer",
                "Helios Auto Parts | India",
                "Customer Event",
                "second assembly line",
                "2025-09",
                None,
            ],
        ]
    )
    a, b = CE.parse(ev)
    assert (a.customer, a.region, a.t_end - a.t_start) == ("Orion Driveline", "North America", 1)
    assert b.t_end is None and b.region == "India"


def test_ramp_effect_bounds():
    ramp = np.array([-1.0, -0.5, -0.1])
    assert list(S.ramp_effect(ramp, np.array([-1, 0, 2, 3]))) == [0.0, -1.0, -0.1, 0.0]


def test_event_cells_cover_holiday_catchup_and_prebuy():
    from celeris.analysis import anomalies as AN

    ev = _events(
        [
            [
                "E1",
                "2024-08",
                "2024-08",
                "Region",
                "Europe",
                "Holiday",
                "European summer plant shutdowns",
                "2024-08",
                "2024-08",
            ],
            [
                "E2",
                "2025-01",
                "2025-01",
                "Global",
                "All",
                "Price Change",
                "Annual list-price increase of about 3.7% effective 1 January",
                "2025-01",
                "2025-01",
            ],
        ]
    )
    cells = AN.event_cells(ev)
    assert ("Europe", "2024-08") in cells and ("Europe", "2024-09") in cells
    assert {("All", m) for m in ["2024-11", "2024-12", "2025-01", "2025-02"]} <= cells


def test_dead_series_is_lost_and_not_dumped():
    """A series with 12 zero months must be a lost account (shutdown detection must not hide it)."""
    t = np.arange(36)
    y = np.r_[np.tile([0.0, 90.0, 45.0], 8), np.zeros(12)]
    hist = pd.DataFrame(
        {"SKU_ID": "X-001", "Region": "Europe", "t": t, "y": y, "regime": "T0", "on": P.on_mask("T0", t)}
    )
    cal = S.calendars(hist, S.Params())
    assert bool(cal.loc[("X-001", "Europe"), "lost"])


def test_prebuy_threshold_drops_small_increases():
    from celeris.features.drivers import PRICE_INCREASE, prebuy_features

    t = P.month_index(["2022-12", "2023-01", "2023-12", "2024-01"])  # before the 9 % and the 4.5 % increases
    all_sizes = prebuy_features(t)
    big_only = prebuy_features(t, min_pct=6.0)
    assert all_sizes[0, 1] == PRICE_INCREASE[2023] and all_sizes[2, 1] == PRICE_INCREASE[2024]
    assert big_only[0, 1] == PRICE_INCREASE[2023] and big_only[1, 2] == PRICE_INCREASE[2023]
    assert big_only[2].sum() == 0 and big_only[3].sum() == 0


def test_pool_adjacent_makes_phase_out_monotone():
    from celeris.models.structural import pool_adjacent

    v = np.array([-1.0, -0.6, -0.35, -0.27, -0.07, -0.12])  # noise: month 4 above month 5 before EOL
    out = pool_adjacent(v, np.ones(6))
    assert np.all(np.diff(out) >= 0)
    assert out[4] == pytest.approx(-0.095) and out[5] == pytest.approx(-0.095)
    assert np.allclose(out[:4], v[:4])  # already ordered: unchanged
    weighted = pool_adjacent(np.array([1.0, 0.0]), np.array([3.0, 1.0]))
    assert np.allclose(weighted, 0.75)
