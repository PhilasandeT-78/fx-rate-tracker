# Rand Exchange Rate Tracker

An end-to-end data pipeline that pulls daily exchange rates for the South African rand, stores them in Postgres (Supabase), trains forecasting models on the history, and serves everything through a Streamlit dashboard. A GitHub Actions job runs the whole thing every weekday.

The rates are shown as "how many rand does one unit of foreign currency cost", so a USD value of 18.50 means R18.50 buys one US dollar.

```mermaid
flowchart LR
    A[Frankfurter API] -->|extract| B[Validate and reshape]
    B -->|upsert| C[(Supabase Postgres)]
    C --> D[Train and score models]
    D -->|forecasts and metrics| C
    C --> E[Streamlit dashboard]
    F[GitHub Actions, weekdays] -.-> A
    F -.-> D
```

## What it does

**Extract.** Calls the [Frankfurter](https://frankfurter.dev) v2 API (free, no key) for ZAR against USD, EUR, GBP, JPY, AUD and CNY. Requests are split into one-year windows and retried with backoff on transient errors.

**Transform.** Drops the API's identity rows, checks that dates parse and rates are positive and finite, removes duplicates, and converts each rate to rand per unit. Unusually large one-day moves are logged as warnings rather than failing the run.

**Load.** Writes to Supabase with upserts, so running the pipeline twice never creates duplicates. The raw API payload is kept in its own table, separate from the cleaned data. Each run re-fetches the last seven days because blended rates can be revised slightly after first publication.

**Model.** Predicts the next business day's rate for each currency. Features are lagged returns, rolling mean and volatility, distance from the 20-day average and day of week. Ridge regression and gradient boosting are compared against a naive baseline ("tomorrow equals today") on a later, held-out slice of the history rather than a random split.

**Dashboard.** Price chart with moving averages, rolling volatility, a table of unusual days (return z-score against the previous 60 days), and the forecasts next to each model's held-out error.

## A note on the results

Exchange rates behave much like a random walk, so beating the naive baseline is hard and often impossible. The dashboard shows each model's error relative to naive for exactly that reason. If a model does not beat it for a currency, that is a real finding, not a bug.

## Project layout

```
common/      settings and the database connection
etl/         extract.py, transform.py, load.py, run.py
ml/          features.py, train.py
app/         dashboard.py (Streamlit)
sql/         schema.sql (tables are created automatically on first run)
tests/       unit tests for extract, transform, features and training
.github/workflows/
  ci.yml         runs the tests on every push
  pipeline.yml   runs ETL then training every weekday
```

## Run it locally

You need Python 3.11 or newer and a free [Supabase](https://supabase.com) project.

```bash
git clone <your-repo-url> && cd fx-rate-tracker
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then paste your Supabase connection string

python -m etl.run           # first run backfills history from 2020
python -m ml.train          # trains models and stores forecasts
streamlit run app/dashboard.py
```

Run the tests with `python -m pytest`.

### Configuration

Set these in `.env` or as environment variables. Only `DATABASE_URL` is required.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | none | Supabase Postgres connection string |
| `FX_BASE` | `ZAR` | Currency the rates are expressed in |
| `FX_QUOTES` | `USD,EUR,GBP,JPY,AUD,CNY` | Currencies to track |
| `FX_BACKFILL_START` | `2020-01-01` | Where the first run starts loading |
| `FX_REVISION_DAYS` | `7` | How far back each run re-fetches |

## Automation

Add your connection string as a repository secret called `DATABASE_URL` (Settings, Secrets and variables, Actions). Use Supabase's **session pooler** string, because GitHub-hosted runners often cannot reach the direct connection, which is IPv6-only.

`pipeline.yml` runs on weekdays at 17:30 UTC and can also be started by hand from the Actions tab. GitHub pauses scheduled workflows on public repositories after 60 days without repository activity, so re-enable it from the Actions tab if that happens.

## Deploying the dashboard

On [Streamlit Community Cloud](https://streamlit.io/cloud), point a new app at `app/dashboard.py` and add this under Secrets:

```toml
DATABASE_URL = "postgresql://..."
```

## Database

Four tables: `raw_rates` (API payloads as received), `fx_rates` (cleaned daily rates, keyed on date, base and currency), `fx_forecasts` and `model_metrics`. Row level security is enabled with no policies, so nothing is exposed through Supabase's public REST API. The pipeline and dashboard connect directly to Postgres.

## Limits

- Rates are reference rates published once a day, not live market quotes, and there are no values for weekends or public holidays.
- This is a learning and portfolio project. Nothing here is financial advice.

Exchange rates: [Frankfurter](https://frankfurter.dev).
