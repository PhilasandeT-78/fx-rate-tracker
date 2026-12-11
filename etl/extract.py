"""Extract: pull exchange rates from the Frankfurter API (v2).

v2 returns a flat list of records, one per date and currency pair:
    {"date": "2024-01-15", "base": "ZAR", "quote": "USD", "rate": 0.0533}
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from common import config

log = logging.getLogger(__name__)


def build_session() -> requests.Session:
    """A session that retries transient failures with backoff and honours Retry-After."""
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "fx-rate-tracker (portfolio project)"
    return session


def date_chunks(start: date, end: date, days: int = 365) -> Iterator[tuple[date, date]]:
    """Split a long range into windows so one failed request doesn't lose everything."""
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=days - 1), end)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def fetch_chunk(session: requests.Session, start: date, end: date) -> list[dict]:
    params = {
        "from": start.isoformat(),
        "to": end.isoformat(),
        "base": config.BASE_CURRENCY,
        "quotes": ",".join(config.QUOTE_CURRENCIES),
    }
    response = session.get(f"{config.API_BASE_URL}/rates", params=params, timeout=60)
    if response.status_code == 404:
        # The API answers 404 when the window holds no data (e.g. a weekend).
        log.info("No data for %s to %s", start, end)
        return []
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected response shape from API: {type(payload).__name__}")
    return payload


def extract(start: date, end: date, session: requests.Session | None = None) -> list[dict]:
    """Return one dict per fetched window, keeping the raw records for the raw_rates table."""
    session = session or build_session()
    chunks = []
    for chunk_start, chunk_end in date_chunks(start, end):
        records = fetch_chunk(session, chunk_start, chunk_end)
        log.info("Fetched %d records for %s to %s", len(records), chunk_start, chunk_end)
        chunks.append({"range_from": chunk_start, "range_to": chunk_end, "records": records})
    return chunks
