"""Series panel and ordering-regime detection.

The panel is a complete Series x Month grid (from a series' first observation to the
end of training) with the cleaned order quantity ``y`` (NaN = missing row, which is
*not* a zero), stockout information and static attributes.

Ordering regimes
----------------
Customers order on a fixed cycle that is phase-locked to the calendar:

    M    every month
    B<k> every 2nd month         (orders when t % 2 == k)
    Q<k> every 3rd month         (orders when t % 3 == k)
    T<k> 2 of every 3 months     (skips when t % 3 == k)

where t counts months since 2019-01. Cycles change over time, so each series is
segmented with a Viterbi pass over these 9 states: a mismatch between the observed
order indicator and the state costs ``MISS``/``EXTRA`` and changing state costs
``SWITCH``. The state of the last month is projected into the forecast window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C

BASE = pd.Period(C.TRAIN_START, freq="M")

STATES = ["M", "B0", "B1", "Q0", "Q1", "Q2", "T0", "T1", "T2"]
PERIOD = {"M": 1, "B": 2, "Q": 3, "T": 3}
CYCLE_NAME = {"M": "monthly", "B": "every 2nd month", "Q": "quarterly", "T": "2 of every 3 months"}


def regime_name(state: str) -> str:
    """Plain-language ordering cycle for a regime code (phase dropped): 'Q1' -> 'quarterly'."""
    return CYCLE_NAME.get(str(state)[:1], str(state))

MISS = 1.0     # expected order month observed as zero (holiday, stockout, noise)
EXTRA = 2.0    # order observed in an expected off month
SWITCH = 5.0   # changing ordering regime


def month_index(dates: pd.Series | np.ndarray) -> np.ndarray:
    p = pd.PeriodIndex(pd.Series(dates).astype(str), freq="M")
    return (p - BASE).map(lambda x: x.n).to_numpy()


def index_to_month(t: np.ndarray | int) -> np.ndarray:
    return (BASE + np.asarray(t)).astype(str) if np.ndim(t) else str(BASE + int(t))


def on_mask(state: str, t: np.ndarray) -> np.ndarray:
    """Whether ``state`` places an order in absolute month(s) ``t``."""
    t = np.asarray(t)
    if state == "M":
        return np.ones_like(t, dtype=bool)
    kind, k = state[0], int(state[1])
    if kind == "B":
        return t % 2 == k
    if kind == "Q":
        return t % 3 == k
    return t % 3 != k  # T


_ON = None


def _on_table(n: int) -> np.ndarray:
    global _ON
    if _ON is None or _ON.shape[1] < n:
        t = np.arange(max(n, 200))
        _ON = np.stack([on_mask(s, t) for s in STATES])
    return _ON[:, :n]


def viterbi_regimes(t0: int, y: np.ndarray) -> np.ndarray:
    """Most likely regime index per month for one series starting at month ``t0``."""
    n = len(y)
    on = _on_table(t0 + n)[:, t0:t0 + n]                       # (S, n)
    obs = ~np.isnan(y)
    pos = np.nan_to_num(y) > 0
    emit = np.where(on, np.where(obs & ~pos, MISS, 0.0), np.where(obs & pos, EXTRA, 0.0))
    S = len(STATES)
    trans = np.full((S, S), SWITCH)
    np.fill_diagonal(trans, 0.0)
    cost = emit[:, 0].copy()
    back = np.zeros((n, S), dtype=np.int8)
    for i in range(1, n):
        tot = cost[:, None] + trans                              # from x to
        back[i] = tot.argmin(0)
        cost = tot.min(0) + emit[:, i]
    path = np.empty(n, dtype=np.int8)
    path[-1] = cost.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def build_panel(train: pd.DataFrame, sku: pd.DataFrame, stock: pd.DataFrame,
                end: str = C.TRAIN_END) -> pd.DataFrame:
    """Complete Series x Month grid with cleaned orders, stockouts and regimes."""
    tr = train[train["Date"] <= end].copy()
    tr["t"] = month_index(tr["Date"])
    key = ["SKU_ID", "Region"]
    first = tr.groupby(key)["t"].min().rename("t_first")
    t_end = int(month_index([end])[0])
    rows = [(s, r, t) for (s, r), t0 in first.items() for t in range(t0, t_end + 1)]
    g = pd.DataFrame(rows, columns=[*key, "t"])
    g = g.merge(tr[[*key, "t", "Units_Sold", "Customer_Name", "Sales_Channel", "dq_flags"]],
                on=[*key, "t"], how="left")
    g["y"] = g.pop("Units_Sold").astype(float)
    g["Date"] = index_to_month(g["t"].to_numpy())

    st = stock[stock["Date"] <= end][["Date", *key, "Requested_Units", "Carried_In_Units",
                                       "Shipped_Units", "Lost_Units"]]
    g = g.merge(st, on=["Date", *key], how="left")
    g["stockout"] = g["Requested_Units"].notna()

    # customer / channel can be missing on missing rows: carry the series' last known value
    g = g.sort_values([*key, "t"])
    for c in ("Customer_Name", "Sales_Channel"):
        g[c] = g.groupby(key)[c].ffill()
        g[c] = g.groupby(key)[c].bfill()
    attrs = sku.set_index("SKU_ID")[["Product_Family", "Business_Unit", "Powertrain_Application",
                                     "Size_Class", "Launch_Date", "EOL_Date", "Replaces_SKU"]]
    g = g.join(attrs, on="SKU_ID")

    return assign_regimes(g.reset_index(drop=True))


def viterbi_batch(Y: np.ndarray) -> np.ndarray:
    """Vectorised Viterbi for many series at once.

    ``Y`` is (N, T) on the absolute month grid with NaN for unobserved months (including
    months before a series starts, which cost nothing in any state). Returns (N, T) state
    indices. Equivalent to ``viterbi_regimes`` per series.
    """
    N, T = Y.shape
    on = _on_table(T)                                            # (S, T)
    obs = ~np.isnan(Y)
    pos = np.nan_to_num(Y) > 0
    S = len(STATES)
    trans = np.full((S, S), SWITCH)
    np.fill_diagonal(trans, 0.0)
    cost = np.zeros((N, S))
    back = np.zeros((T, N, S), dtype=np.int8)
    for t in range(T):
        e = np.where(on[None, :, t], np.where((obs[:, t] & ~pos[:, t])[:, None], MISS, 0.0),
                     np.where((obs[:, t] & pos[:, t])[:, None], EXTRA, 0.0))
        if t:
            tot = cost[:, :, None] + trans[None]                 # (N, from, to)
            back[t] = tot.argmin(1)
            cost = tot.min(1)
        cost = cost + e
    path = np.empty((N, T), dtype=np.int8)
    path[:, -1] = cost.argmin(1)
    rows = np.arange(N)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[t, rows, path[:, t]]
    return path


def assign_regimes(g: pd.DataFrame) -> pd.DataFrame:
    """(Re)compute the Viterbi ordering regime and on-cycle flag from the rows in ``g``.

    Viterbi is a smoother: the state at month t depends on later data. Backtests must
    therefore call this on the history cut at the origin (see ``backtest.make_fold``).
    """
    g = g.copy()
    sid = g.groupby(["SKU_ID", "Region"], sort=False).ngroup().to_numpy()
    t = g["t"].to_numpy()
    Y = np.full((sid.max() + 1, t.max() + 1), np.nan)
    Y[sid, t] = g["y"].to_numpy()
    reg = viterbi_batch(Y)[sid, t]
    g["regime"] = np.array(STATES)[reg]
    g["on"] = _on_table(t.max() + 1)[reg, t]
    return g
