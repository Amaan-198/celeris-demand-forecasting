"""Every dashboard page renders without an exception, through the real navigation, with no
filters and with edge-case selections (a launch without history, a lost account, one region,
an end-of-life SKU, a SKU with history but no forecast, a narrow customer x channel).

Needs the pipeline outputs; skipped when they are missing (e.g. on a fresh clone)."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from celeris import artifacts as A  # noqa: E402

NEEDED = [
    "panel",
    "train_clean",
    "forecast_detailed",
    "backtest_rows",
    "anomaly_register",
    "leadlag",
    "latent_demand",
    "elasticities",
    "model_card",
]
pytestmark = pytest.mark.skipif(not all(A.exists(n) for n in NEEDED), reason="pipeline outputs missing")

import menu  # noqa: E402

# values that should never reach the screen (a division by zero or a missing value printed as text)
BAD = re.compile(r"(?<![A-Za-z])(nan|NaN|inf|None|NaT)(?![A-Za-z])|−?nan%|[+]inf")
PAGES = [p.path for pages in menu.GROUPS.values() for p in pages]
CASES = {
    "all": {},
    "launch": {"f_SKU_ID": ["PTC-029"]},
    "lost": {"f_SKU_ID": ["BSS-034"]},
    "region": {"f_Region": ["Middle East & Africa"]},
    "eol": {"f_SKU_ID": ["PTC-005"]},
    "ended": {"f_SKU_ID": ["HYD-020"]},  # history only: replaced before the forecast window
    "narrow": {"f_Customer_Name": ["Kestrel Mobility"], "f_Sales_Channel": ["Aftermarket"]},
}


@pytest.mark.parametrize("case", list(CASES))
def test_every_page_renders(case):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    for k, v in CASES[case].items():
        at.session_state[k] = v
    failed, garbage = {}, {}
    for page in PAGES:
        at.switch_page(page).run()
        if at.exception:
            failed[page] = [e.value for e in at.exception]
            continue
        # text a reader would see: markdown (readouts, notes, headings), info boxes, captions
        shown = [m.value for m in at.markdown] + [m.value for m in at.info] + [m.value for m in at.caption]
        bad = [t for t in shown if BAD.search(re.sub(r"<[^>]+>", " ", str(t)))]
        if bad:
            garbage[page] = [b[:160] for b in bad]
    assert not failed, failed
    assert not garbage, garbage


def test_reset_clears_filters():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    at.session_state["f_Region"] = ["Europe"]
    at.switch_page("views/demand_explorer.py").run()
    assert not at.exception
    at.button[0].click().run()  # the filter bar's Reset (drawn first, in app.py)
    assert not at.exception, [e.value for e in at.exception]
    assert all(not ms.value for ms in at.multiselect[:5])


def test_accuracy_model_toggle():
    # every model in the toggle, including seasonal naive (the replay compares a model with seasonal naive)
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    at.switch_page("views/forecast_accuracy.py").run()
    for opt in at.segmented_control[0].options:
        at.segmented_control[0].set_value(opt).run()
        assert not at.exception, (opt, [e.value for e in at.exception])


def test_zero_forecast_planning_pages():
    """A lost account still has forecast rows, but a zero base cannot support percentage comparisons."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
    at.session_state["f_SKU_ID"] = ["BSS-034"]
    at.session_state["f_Region"] = ["North America"]
    for page in ("views/what_if.py", "views/procurement.py"):
        at.switch_page(page).run()
        assert not at.exception, [e.value for e in at.exception]
        assert any("zero forecast demand" in box.value for box in at.info)
