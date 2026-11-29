"""Page registry: one place for each page's file, menu group, title, icon and subtitle."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    file: str  # views/<file>.py, also the URL path
    title: str
    icon: str  # Material Symbols name
    subtitle: str
    filters: bool = True  # shows the shared filter bar

    @property
    def path(self) -> str:
        return f"views/{self.file}.py"


GROUPS: dict[str, list[Page]] = {
    "Start here": [
        Page(
            "executive",
            "Executive overview",
            "dashboard",
            "History and the 19-month forecast on one timeline, what matters most, and where the volume is.",
        ),
        Page(
            "discoveries",
            "What the data hides",
            "lightbulb",
            "Orders are not demand: what the sales history shows, why it matters and what to do, in four chapters.",
            False,
        ),
    ],
    "Read the history": [
        Page(
            "data_health",
            "Data health",
            "fact_check",
            "What was wrong in the raw ERP extract, how many rows each issue touched, and what was done.",
        ),
        Page(
            "demand_explorer",
            "Demand explorer",
            "travel_explore",
            "Drill from family to SKU, region and customer: seasonality, zero months, ordering cycles, lifecycle.",
        ),
        Page(
            "anomaly_monitor",
            "Anomaly monitor",
            "troubleshoot",
            "Every flagged point with its type, reason and action. Errors were fixed; real events were modelled.",
        ),
        Page(
            "stockouts",
            "Stockouts & lost sales",
            "inventory_2",
            "Months where shipments fell short of what customers asked for.",
        ),
        Page(
            "drivers",
            "Macro drivers & EV shift",
            "query_stats",
            "Which indicator leads which family, at what lag, whether that holds, and the shift to EVs.",
            False,
        ),
    ],
    "Check the forecast": [
        Page(
            "forecast_method",
            "How the forecast works",
            "conversion_path",
            "One series from recorded orders to the forecast: orders, the monthly demand behind them, "
            "the forecast of that demand, and the orders it implies.",
        ),
        Page(
            "forecast_accuracy",
            "Forecast & accuracy",
            "target",
            "The forecast against history, and how accurate the method was when replayed on past years.",
        ),
        Page(
            "lifecycle",
            "Launches & end-of-life",
            "autorenew",
            "Successors ramp up while predecessors fade out; nothing sells after end of life.",
            False,
        ),
        Page(
            "what_if",
            "What-if scenarios",
            "tune",
            "Move an indicator, the EV index or a price increase and see how the forecast responds.",
        ),
    ],
    "Make a plan": [
        Page(
            "procurement",
            "Procurement plan",
            "local_shipping",
            "What to buy per SKU and month to a chosen service level, and when to release the order.",
        ),
        Page(
            "exceptions",
            "Planner exceptions",
            "flag",
            "SKU-region pairs where the forecast departs from recent demand or rests on a judgement to confirm.",
        ),
        Page("downloads", "Data download", "download", "Filtered extracts of every pipeline output."),
    ],
}

BY_FILE = {p.file: p for pages in GROUPS.values() for p in pages}
