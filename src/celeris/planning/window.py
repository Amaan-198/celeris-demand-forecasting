"""The forecast window and the history periods measured against it, derived from the data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Window:
    start: str  # first forecast month, 'YYYY-MM'
    end: str  # last forecast month

    @classmethod
    def from_dates(cls, dates) -> "Window":
        d = pd.Series(dates).astype(str)
        return cls(d.min(), d.max())

    @property
    def months(self) -> int:
        return (pd.Period(self.end, "M") - pd.Period(self.start, "M")).n + 1

    @property
    def last_actual(self) -> str:
        """Last month of history (the month before the forecast starts)."""
        return self.shift(-1)

    def shift(self, n: int) -> str:
        """Month ``n`` months after the forecast start (negative = before)."""
        return str(pd.Period(self.start, "M") + n)

    def recent(self, n: int = 12) -> tuple[str, str]:
        """First and last month of the ``n`` months of history before the forecast."""
        return self.shift(-n), self.last_actual

    def label(self, month: str | None = None) -> str:
        return pd.Period(month or self.start, "M").strftime("%b %Y")
