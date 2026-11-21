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
