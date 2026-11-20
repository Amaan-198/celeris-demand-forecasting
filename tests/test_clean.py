import numpy as np
import pandas as pd
import pytest

from celeris import config as C
from celeris.data import clean as cl


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2024-03", "2024-03"),
        ("2024/3", "2024-03"),
        ("2024-03-01", "2024-03"),
        ("03/2024", "2024-03"),
        ("03-2024", "2024-03"),
        ("Mar 2024", "2024-03"),
        ("Mar-2024", "2024-03"),
        ("2024-13", None),
        ("garbage", None),
        (None, None),
    ],
)
def test_parse_month(raw, expected):
    assert cl.parse_month(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("thm-007", "THM-007"),
        ("BSS032", "BSS-032"),
        (" PTC-017", "PTC-017"),
        ("PMP_023", "PMP-023"),
        ("CSS-31", "CSS-031"),
    ],
)
def test_normalize_sku(raw, expected):
    assert cl.normalize_sku(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("APAC", "Asia Pacific"),
        ("ME&A", "Middle East & Africa"),
        ("N. America", "North America"),
        ("latin-america", "Latin America"),
        ("EU", "Europe"),
        (None, None),
    ],
)
def test_normalize_region(raw, expected):
    assert cl.normalize_region(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Slaris Automotive", "Solaris Automotive"),
        ("Vantara Auto Inc.", "Vantara Auto"),
        ("QUANTUM  DRIVE SYSTEMS", "Quantum Drive Systems"),
        ("Aex Tier One", "Apex Tier One"),
        ("quantumdrive systems", "Quantum Drive Systems"),
    ],
)
def test_normalize_customer(raw, expected):
    assert cl.normalize_customer(raw) == expected


def test_channel_aliases():
    assert cl.normalize_channel("T1 Distributor") == "Tier-1 Distributor"
    assert cl.normalize_channel("OEM Direct") == "Direct OEM"
    assert cl.normalize_channel("After-market") == "Aftermarket"


@pytest.fixture(scope="module")
def train_clean():
    path = C.PROCESSED / "train_clean.parquet"
    if not path.exists():
        pytest.skip("run `python -m celeris.pipeline clean` first")
    return pd.read_parquet(path)


def test_clean_invariants(train_clean):
    df = train_clean
    assert not df.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert df["Date"].between(C.TRAIN_START, C.TRAIN_END).all()
    assert set(df["Region"]) <= set(C.REGIONS)
    assert set(df["Sales_Channel"]) <= set(C.CHANNELS)
    assert set(df["Customer_Name"]) <= set(C.CUSTOMERS)
    u = df["Units_Sold"].dropna()
    assert (u >= 0).all() and np.allclose(u, u.round())
    ok = df["Units_Sold"].notna()
    assert np.allclose(
        df.loc[ok, "Revenue_USD"], (df.loc[ok, "Units_Sold"] * df.loc[ok, "Unit_Price_USD"]).round(2), atol=0.01
    )


def test_price_is_one_per_sku_year(train_clean):
    df = train_clean
    sur = df["Date"].between(C.SURCHARGE["start"], C.SURCHARGE["end"])
    base = df["Unit_Price_USD"] / np.where(sur, C.SURCHARGE["factor"], 1)
    g = base.groupby([df["SKU_ID"], df["Year"]])
    assert ((g.max() / g.min() - 1) < 1e-3).all()
