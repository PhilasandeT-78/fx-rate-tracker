"""Transform: validate the raw records and reshape them for the fx_rates table.

The API quotes rates as "1 BASE = x QUOTE" (e.g. 1 ZAR = 0.055 USD). For a rand-focused
tracker it reads better the other way round, so we also store base_per_unit = 1 / rate,
i.e. how many rand one dollar costs.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

REQUIRED_FIELDS = {"date", "base", "quote", "rate"}
OUTPUT_COLUMNS = ["rate_date", "base", "currency", "rate", "base_per_unit"]

# A move this large in one day is suspicious for these currencies. We warn rather than fail,
# because real shocks do happen (and a failed pipeline hides them).
SPIKE_WARNING_THRESHOLD = 0.10


class ValidationError(ValueError):
    """Raised when the API data breaks an expectation we rely on downstream."""


def transform(records: list[dict], base: str) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.DataFrame(records)

    missing = REQUIRED_FIELDS - set(df.columns)
    if missing:
        raise ValidationError(f"API records are missing fields: {sorted(missing)}")

    df = df[list(REQUIRED_FIELDS)].copy()

    # The API includes an identity row (base == quote, rate 1). It carries no information.
    df = df[df["quote"] != df["base"]]

    if not (df["base"] == base).all():
        raise ValidationError(f"Expected every record to have base {base}")

    df["rate_date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

    if df["rate_date"].isna().any():
        raise ValidationError("Found records with an unparseable date")
    if df["rate"].isna().any() or not np.isfinite(df["rate"]).all():
        raise ValidationError("Found records with a missing or non-finite rate")
    if (df["rate"] <= 0).any():
        raise ValidationError("Found records with a rate that is zero or negative")

    df = df.rename(columns={"quote": "currency"})
    df["currency"] = df["currency"].str.upper()

    # Keep the last record if the API ever repeats a (date, currency) pair.
    df = df.drop_duplicates(subset=["rate_date", "currency"], keep="last")

    df["base_per_unit"] = (1.0 / df["rate"]).round(6)
    df = df[OUTPUT_COLUMNS].sort_values(["currency", "rate_date"]).reset_index(drop=True)

    _warn_on_spikes(df)
    return df


def _warn_on_spikes(df: pd.DataFrame) -> None:
    changes = df.groupby("currency")["base_per_unit"].pct_change().abs()
    spikes = df[changes > SPIKE_WARNING_THRESHOLD]
    for row in spikes.itertuples():
        log.warning(
            "Large one-day move for %s on %s (base_per_unit=%s)",
            row.currency, row.rate_date.date(), row.base_per_unit,
        )
