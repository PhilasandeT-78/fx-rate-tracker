-- Idempotent: safe to run on every pipeline start.
-- Row level security is switched on with no policies, so the tables are not
-- readable through Supabase's public REST API. The pipeline and dashboard connect
-- straight to Postgres with the database role, which is not affected by RLS.

CREATE TABLE IF NOT EXISTS raw_rates (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    fetched_at    timestamptz NOT NULL DEFAULT now(),
    source        text        NOT NULL,
    range_from    date        NOT NULL,
    range_to      date        NOT NULL,
    record_count  integer     NOT NULL,
    payload       jsonb       NOT NULL
);

CREATE TABLE IF NOT EXISTS fx_rates (
    rate_date      date           NOT NULL,
    base           text           NOT NULL,
    currency       text           NOT NULL,
    rate           numeric(18, 8) NOT NULL CHECK (rate > 0),
    base_per_unit  numeric(18, 6) NOT NULL CHECK (base_per_unit > 0),
    loaded_at      timestamptz    NOT NULL DEFAULT now(),
    PRIMARY KEY (rate_date, base, currency)
);

CREATE INDEX IF NOT EXISTS idx_fx_rates_currency_date ON fx_rates (base, currency, rate_date);

CREATE TABLE IF NOT EXISTS fx_forecasts (
    base                     text           NOT NULL,
    currency                 text           NOT NULL,
    model                    text           NOT NULL,
    target_date              date           NOT NULL,
    predicted_base_per_unit  numeric(18, 6) NOT NULL,
    generated_at             timestamptz    NOT NULL DEFAULT now(),
    PRIMARY KEY (base, currency, model, target_date)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    base                  text        NOT NULL,
    currency              text        NOT NULL,
    model                 text        NOT NULL,
    mae                   double precision NOT NULL,
    rmse                  double precision NOT NULL,
    directional_accuracy  double precision,
    n_test                integer     NOT NULL,
    test_start            date        NOT NULL,
    test_end              date        NOT NULL,
    trained_at            timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (base, currency, model)
);

ALTER TABLE raw_rates     ENABLE ROW LEVEL SECURITY;
ALTER TABLE fx_rates      ENABLE ROW LEVEL SECURITY;
ALTER TABLE fx_forecasts  ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_metrics ENABLE ROW LEVEL SECURITY;
