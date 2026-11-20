"""Simple benchmark forecasters (backtest-compatible)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_naive(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
    """Value of the same calendar month in the last 12 months (keeps cycle phase,
    because every ordering period divides 12)."""
    t0 = hist["t"].max()
    last = hist[hist["t"] > t0 - 12][["SKU_ID", "Region", "t", "y"]].copy()
    last["moy"] = last["t"] % 12
    last = last.groupby(["SKU_ID", "Region", "moy"])["y"].mean()
    k = keys.assign(moy=keys["t"] % 12)
    f = k.join(last.rename("f"), on=["SKU_ID", "Region", "moy"])["f"]
    mean12 = hist[hist["t"] > t0 - 12].groupby(["SKU_ID", "Region"])["y"].mean()
    fb = keys.join(mean12.rename("fb"), on=["SKU_ID", "Region"])["fb"]
    return f.fillna(fb).fillna(0).to_numpy()


def flat_mean(window: int = 12):
    def fn(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
        t0 = hist["t"].max()
        m = hist[hist["t"] > t0 - window].groupby(["SKU_ID", "Region"])["y"].mean()
        return keys.join(m.rename("f"), on=["SKU_ID", "Region"])["f"].fillna(0).to_numpy()

    fn.__name__ = f"flat_mean_{window}"
    return fn


# --------------------------------------------------------------------------- intermittent
def _croston_series(y: np.ndarray, alpha: float, variant: str) -> float:
    """One-step (flat) forecast per month: Croston, SBA (bias-corrected) or TSB."""
    y = y[~np.isnan(y)]
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    if variant == "tsb":  # Teunter-Syntetos-Babai: demand probability
        p, z = 1.0 if y[0] > 0 else 0.0, y[nz[0]]
        for v in y:
            p = p + alpha * ((v > 0) - p)
            if v > 0:
                z = z + alpha * (v - z)
        return p * z
    z, q, gap = y[nz[0]], float(nz[0] + 1), 1
    for v in y[nz[0] + 1 :]:
        if v > 0:
            z = z + alpha * (v - z)
            q = q + alpha * (gap - q)
            gap = 1
        else:
            gap += 1
    f = z / q
    return f * (1 - alpha / 2) if variant == "sba" else f


def croston(variant: str = "croston", alpha: float = 0.1, window: int = 48):
    """Croston-family forecaster on unconstrained demand (Requested where stockout)."""

    def fn(hist: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
        t0 = hist["t"].max()
        h = hist[hist["t"] > t0 - window]
        y = h["Requested_Units"].where(h["stockout"], h["y"])
        f = pd.Series(
            {
                k: _croston_series(v, alpha, variant)
                for k, v in y.groupby([h["SKU_ID"], h["Region"]]).apply(np.asarray).items()
            },
            name="f",
        )
        f.index = f.index.set_names(["SKU_ID", "Region"])
        return keys.join(f, on=["SKU_ID", "Region"])["f"].fillna(0).to_numpy()

    fn.__name__ = variant
    return fn


def intermittency_class(y: np.ndarray) -> str:
    """Syntetos-Boylan-Croston class from ADI (mean interval) and CV^2 of non-zero sizes."""
    y = y[~np.isnan(y)]
    nz = y[y > 0]
    if len(nz) < 2:
        return "insufficient"
    adi = len(y) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"
