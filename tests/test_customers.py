"""Evidence functions for the v2 findings (celeris/analysis/customers.py) on small synthetic panels."""

import numpy as np
import pandas as pd

from celeris.analysis import customers as C
from celeris.data import panel as P


def _panel(series: dict, start: str = "2023-01", **cols) -> pd.DataFrame:
    """series: {(sku, region, customer): list of units} -> panel rows (monthly buyers, no stockouts)."""
    rows = []
    t0 = int(P.month_index(pd.Series([start]))[0])
    for (sku, reg, cust), ys in series.items():
        for i, y in enumerate(ys):
            rows.append(
                dict(SKU_ID=sku, Region=reg, Customer_Name=cust, t=t0 + i, Date=P.index_to_month(t0 + i), y=float(y))
            )
    p = pd.DataFrame(rows)
    p = p.assign(stockout=False, Requested_Units=np.nan, regime="M", dq_flags="", Sales_Channel="Direct OEM")
    return p.assign(Product_Family="F", **cols)


def test_account_losses_counts_warning_runs():
    full = [10] * 42
    lost = [10] * 30 + [0] * 12  # stops for good after month 30
    blip = [10] * 10 + [0, 0] + [10] * 30  # misses two months, comes back
    p = _panel({("A", "R", "c1"): full, ("B", "R", "c1"): lost, ("C", "R", "c2"): blip})
    r = C.account_losses(p, [("B", "R")])
    w = r["warning"].set_index("missed")
    assert r["accounts"] == 1 and r["level12"] == 1.0  # full volume up to the end
    assert w.at[2, "runs"] == 2 and w.at[2, "gone"] == 1  # one came back, one did not
    assert w.at[3, "runs"] == 1 and w.at[3, "share"] == 1.0


def test_open_run_shorter_than_rule_is_left_out():
    p = _panel({("A", "R", "c"): [10] * 20 + [0, 0, 0]})  # 3 months open at the end: outcome unknown
    w = C.account_losses(p, [])["warning"].set_index("missed")
    assert w.at[1, "runs"] == 0


def test_customer_event_effect_against_peers():
    x = [10] * 12 + [2, 2] + [10] * 6
    peer = [20] * 20
    p = _panel({("A", "R", "hit"): x, ("B", "R", "other"): peer})
    e = C.customer_event_effect(p, "hit", "R", "2024-01", "2024-02")
    assert np.allclose(e["during"], [0.2, 0.2])
    assert abs(e["lost"] - 1.6) < 1e-9 and abs(e["made_up"]) < 1e-9


def test_capacity_step():
    p = _panel({("A", "R", "grow"): [10] * 12 + [13] * 6, ("B", "R", "other"): [10] * 18})
    c = C.capacity_step(p, "grow", "R", "2024-01")
    assert abs(c["first"] - 1.3) < 1e-9 and abs(c["since"] - 1.3) < 1e-9 and c["months"] == 6


def test_unrecoverable_rows_ignore_deleted_rows():
    p = _panel({("A", "R", "c"): [10, np.nan, np.nan]})
    p.loc[1, "dq_flags"] = "units_missing;"  # row present, units unreadable; row 2 = no row at all
    u = C.unrecoverable_rows(p)
    assert u["rows"].sum() == 1 and u["Date"].tolist() == ["2023-02"]


def test_backorder_double_count():
    p = _panel({("A", "R", "c"): [10, 15, 10]})
    so = pd.DataFrame(
        dict(
            Date=["2023-01"],
            SKU_ID=["A"],
            Region=["R"],
            Requested_Units=[12],
            Carried_In_Units=[0],
            Shipped_Units=[6],
            Backordered_Units=[5],
            Lost_Units=[1],
        )
    )
    b = C.backorder_double_count(p, so)
    assert b["identity_rows"] == 1 and b["unlisted_next"] == 1 and b["twice"] == 5


def test_correction_rank_counts_kinds_not_repeats():
    from celeris.analysis import anomalies as AN

    reg = pd.DataFrame(
        dict(
            category=["data_error"] * 6,
            SKU_ID=["A"] * 4 + ["B"] * 2,
            Region=["R"] * 6,
            Date_From=["2024-01"] * 6,
            type=["master_conflict"] * 4 + ["units_scale", "date_format"],  # A: one issue repeated
        )
    )
    r = AN.correction_rank(reg)
    assert r.index[0] == ("B", "R") and r.loc[("B", "R"), "unit_kinds"] == 1 and r.loc[("A", "R"), "fixes"] == 4
