import pandas as pd

from celeris.analysis import cleaning_examples as X

BASE = dict(
    Date="2024-05",
    Year="2024",
    Month="5",
    SKU_ID="BSS-001",
    Region="Europe",
    Customer_Name="Apex Tier One",
    Sales_Channel="Direct OEM",
    Product_Family="Brake & Safety Systems",
    Business_Unit="Safety & Compliance",
    SKU_Description="Brake Pad Set",
    Units_Sold="40",
    Unit_Price_USD="100.0",
    Revenue_USD="4000.0",
)


def _frames(rows):
    raw = pd.DataFrame([{"Record_ID": rid, **BASE, **r} for rid, r, _, _ in rows])
    clean = pd.DataFrame([{"Record_ID": rid, **BASE, **c, "dq_flags": f} for rid, _, c, f in rows])
    for col in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        clean[col] = pd.to_numeric(clean[col])
    return raw, clean


def test_every_gallery_row_shows_a_real_change():
    raw, clean = _frames(
        [
            ("A", {"Units_Sold": "-40"}, {}, "units_negative;"),
            ("B", {"Region": "Europe "}, {}, "label_region;"),  # stray space is a visible fix
            ("C", {"Customer_Name": "APEX TIER ONE"}, {}, "label_customer_name;"),  # case only: not a typo
            ("D", {"Customer_Name": "Apex Tier Oe"}, {}, "label_customer_name;"),
            ("E", {"Units_Sold": "40.0"}, {}, "units_negative;"),  # same value: never an example
        ]
    )
    g = X.gallery(raw, clean).set_index("error")
    assert (g["raw"] != g["clean"]).all()
    assert g.loc["Units with the wrong sign", "record"] == "A" and g.loc["Units with the wrong sign", "rows"] == 2
    assert g.loc["Region spelled differently", "raw"] == "'Europe '"
    assert g.loc["Customer name misspelled", "record"] == "D"


def test_example_prefers_a_record_with_only_that_error():
    raw, clean = _frames(
        [
            ("A", {"Units_Sold": "4,000"}, {"Units_Sold": "400"}, "units_comma;units_scale_error;"),
            ("B", {"Units_Sold": "4"}, {}, "units_scale_error;"),
        ]
    )
    g = X.gallery(raw, clean).set_index("error")
    assert g.loc["Units off by a power of ten", "record"] == "B"
