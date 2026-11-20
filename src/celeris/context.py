"""Reference data every model may use, loaded once and passed explicitly.

Models never read files themselves: they get the history to learn from (cut at the forecast
origin) and this context (SKU master, events calendar, macro indicators), which describe the
future too. Swapping data therefore never requires touching model code.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import artifacts as A


@dataclass(frozen=True)
class Context:
    sku: pd.DataFrame        # indexed by SKU_ID
    events: pd.DataFrame
    macro: pd.DataFrame

    @classmethod
    def load(cls) -> "Context":
        return cls(sku=A.load("sku_master").set_index("SKU_ID"), events=A.load("events"),
                   macro=A.load("macro_clean"))
