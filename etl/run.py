"""Run the ETL: extract from Frankfurter, transform, load into Supabase.

    python -m etl.run                  # incremental (or full backfill on the first run)
    python -m etl.run --full-refresh   # re-pull everything from FX_BACKFILL_START
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta, timezone

from common import config
from common.db import get_engine, init_schema
from etl.extract import extract
from etl.load import get_latest_date, save_raw, upsert_rates
from etl.transform import transform

log = logging.getLogger("etl")


def main(full_refresh: bool = False) -> int:
    engine = get_engine()
    init_schema(engine)

    latest = get_latest_date(engine, config.BASE_CURRENCY)
    if latest is None or full_refresh:
        start = date.fromisoformat(config.BACKFILL_START)
        log.info("Backfilling from %s", start)
    else:
        start = latest - timedelta(days=config.REVISION_WINDOW_DAYS)
        log.info("Incremental run from %s (latest stored date is %s)", start, latest)

    end = datetime.now(timezone.utc).date()

    chunks = extract(start, end)
    records = [r for c in chunks for r in c["records"]]

    df = transform(records, config.BASE_CURRENCY)
    save_raw(engine, chunks, source="frankfurter-v2")
    loaded = upsert_rates(engine, df)

    log.info("Done. Upserted %d rows covering %s currencies.", loaded, df["currency"].nunique() if loaded else 0)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-refresh", action="store_true", help="ignore stored data and reload from the backfill date")
    args = parser.parse_args()
    raise SystemExit(main(full_refresh=args.full_refresh))
