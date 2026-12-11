"""Settings, read from environment variables (and a local .env file if present)."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("FX_API_URL", "https://api.frankfurter.dev/v2").rstrip("/")

# Rates are stored as "how many BASE does one unit of CURRENCY cost", e.g. ZAR per 1 USD.
BASE_CURRENCY = os.getenv("FX_BASE", "ZAR").strip().upper()
QUOTE_CURRENCIES = [
    c.strip().upper()
    for c in os.getenv("FX_QUOTES", "USD,EUR,GBP,JPY,AUD,CNY").split(",")
    if c.strip()
]

# First run loads history from this date.
BACKFILL_START = os.getenv("FX_BACKFILL_START", "2020-01-01")

# Blended rates can be revised slightly after publication, so every run re-fetches
# this many days before the newest stored date and overwrites them.
REVISION_WINDOW_DAYS = int(os.getenv("FX_REVISION_DAYS", "7"))
