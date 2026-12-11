"""Load: write to Supabase. Every write is an upsert, so re-running the pipeline is safe."""
from __future__ import annotations

import json
import logging
from datetime import date

import pandas as pd
from sqlalchemy import Engine, text

log = logging.getLogger(__name__)

BATCH_SIZE = 1000

UPSERT_RATES = text(
    """
    INSERT INTO fx_rates (rate_date, base, currency, rate, base_per_unit)
    VALUES (:rate_date, :base, :currency, :rate, :base_per_unit)
    ON CONFLICT (rate_date, base, currency) DO UPDATE
    SET rate = EXCLUDED.rate,
        base_per_unit = EXCLUDED.base_per_unit,
        loaded_at = now()
    """
)

INSERT_RAW = text(
    """
    INSERT INTO raw_rates (source, range_from, range_to, record_count, payload)
    VALUES (:source, :range_from, :range_to, :record_count, CAST(:payload AS jsonb))
    """
)


def get_latest_date(engine: Engine, base: str) -> date | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT max(rate_date) FROM fx_rates WHERE base = :base"), {"base": base}
        ).scalar()


def save_raw(engine: Engine, chunks: list[dict], source: str) -> None:
    rows = [
        {
            "source": source,
            "range_from": c["range_from"],
            "range_to": c["range_to"],
            "record_count": len(c["records"]),
            "payload": json.dumps(c["records"]),
        }
        for c in chunks
        if c["records"]
    ]
    if rows:
        with engine.begin() as conn:
            conn.execute(INSERT_RAW, rows)


def upsert_rates(engine: Engine, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    records = df.assign(rate_date=df["rate_date"].dt.date).to_dict("records")
    with engine.begin() as conn:
        for i in range(0, len(records), BATCH_SIZE):
            conn.execute(UPSERT_RATES, records[i : i + BATCH_SIZE])
    return len(records)
