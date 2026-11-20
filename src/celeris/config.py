"""Project paths and canonical reference values."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"

TRAIN_START, TRAIN_END = "2019-01", "2026-10"
TEST_START, TEST_END = "2026-11", "2028-05"

REGIONS = [
    "North America",
    "Europe",
    "Asia Pacific",
    "India",
    "Latin America",
    "Middle East & Africa",
]
REGION_ALIASES = {
    "apac": "Asia Pacific",
    "asia pacific": "Asia Pacific",
    "asia-pacific": "Asia Pacific",
    "eu": "Europe",
    "europe": "Europe",
    "india": "India",
    "latam": "Latin America",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "north america": "North America",
    "n. america": "North America",
    "middle east & africa": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa",
    "mea": "Middle East & Africa",
}

CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
# keys are lowercase with all non-alphanumerics removed
CHANNEL_ALIASES = {
    "directoem": "Direct OEM",
    "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor",
    "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "export": "Export",
}

CUSTOMERS = [
    "Vantara Auto",
    "Helios Auto Parts",
    "Orion Driveline",
    "Quantum Drive Systems",
    "Meridian Assembly",
    "Apex Tier One",
    "Solaris Automotive",
    "Nexon Motor Group",
    "Crestline Manufacturing",
    "Atlas Mideast Components",
    "Falcon Gulf Motors",
    "Kestrel Mobility",
]

# Temporary raw-material surcharge on all invoices (events calendar EV-027).
SURCHARGE = {"start": "2022-07", "end": "2022-12", "factor": 1.06}
