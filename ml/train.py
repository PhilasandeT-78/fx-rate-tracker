"""Train and evaluate next-business-day forecasts for each currency, then store results.

    python -m ml.train

The target is the next-day log return. Predicted rates are rebuilt from it, so every model
is scored on the same thing: how far its predicted rate is from the actual rate.

Exchange rates are close to a random walk, so the honest benchmark is the naive forecast
"tomorrow equals today". A model only earns its place if it beats that on held-out, later data.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import Engine, text

from common import config
from common.db import get_engine, init_schema
from ml.features import FEATURE_COLUMNS, make_features

log = logging.getLogger("ml")

MIN_ROWS = 250
TEST_FRACTION = 0.2


def build_models() -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42
        ),
    }


def _scores(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    err = actual - predicted
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def evaluate(frame: pd.DataFrame, test_fraction: float = TEST_FRACTION) -> list[dict]:
    """Chronological split: fit on the earlier part, score on the later part."""
    labelled = frame.dropna(subset=["target"])
    split = int(len(labelled) * (1 - test_fraction))
    train, test = labelled.iloc[:split], labelled.iloc[split:]

    # Rate we are trying to predict: the actual rate on the following day.
    actual_next = test["rate"] * np.exp(test["target"])
    meta = {"n_test": len(test), "test_start": test.index[0].date(), "test_end": test.index[-1].date()}

    results = []
    naive_mae, naive_rmse = _scores(actual_next.to_numpy(), test["rate"].to_numpy())
    results.append({"model": "naive", "mae": naive_mae, "rmse": naive_rmse, "directional_accuracy": None, **meta})

    for name, model in build_models().items():
        model.fit(train[FEATURE_COLUMNS], train["target"])
        pred_ret = model.predict(test[FEATURE_COLUMNS])
        pred_next = test["rate"].to_numpy() * np.exp(pred_ret)
        mae, rmse = _scores(actual_next.to_numpy(), pred_next)

        moved = test["target"].to_numpy() != 0
        direction = float(np.mean(np.sign(pred_ret[moved]) == np.sign(test["target"].to_numpy()[moved])))
        results.append({"model": name, "mae": mae, "rmse": rmse, "directional_accuracy": direction, **meta})
    return results


def forecast_next(frame: pd.DataFrame) -> tuple[pd.Timestamp, dict[str, float]]:
    """Refit on all labelled data and predict the next business day from the latest row."""
    labelled = frame.dropna(subset=["target"])
    latest = frame.iloc[[-1]]
    last_rate = float(latest["rate"].iloc[0])
    target_date = latest.index[0] + pd.offsets.BDay(1)

    forecasts = {"naive": last_rate}
    for name, model in build_models().items():
        model.fit(labelled[FEATURE_COLUMNS], labelled["target"])
        forecasts[name] = last_rate * float(np.exp(model.predict(latest[FEATURE_COLUMNS])[0]))
    return target_date, forecasts


def load_series(engine: Engine, base: str) -> dict[str, pd.Series]:
    query = text(
        "SELECT rate_date, currency, base_per_unit FROM fx_rates WHERE base = :base ORDER BY rate_date"
    )
    df = pd.read_sql(query, engine, params={"base": base}, parse_dates=["rate_date"])
    df["base_per_unit"] = df["base_per_unit"].astype(float)
    return {
        cur: g.set_index("rate_date")["base_per_unit"] for cur, g in df.groupby("currency")
    }


UPSERT_METRICS = text(
    """
    INSERT INTO model_metrics (base, currency, model, mae, rmse, directional_accuracy,
                               n_test, test_start, test_end, trained_at)
    VALUES (:base, :currency, :model, :mae, :rmse, :directional_accuracy,
            :n_test, :test_start, :test_end, now())
    ON CONFLICT (base, currency, model) DO UPDATE SET
        mae = EXCLUDED.mae, rmse = EXCLUDED.rmse,
        directional_accuracy = EXCLUDED.directional_accuracy,
        n_test = EXCLUDED.n_test, test_start = EXCLUDED.test_start,
        test_end = EXCLUDED.test_end, trained_at = now()
    """
)

UPSERT_FORECAST = text(
    """
    INSERT INTO fx_forecasts (base, currency, model, target_date, predicted_base_per_unit, generated_at)
    VALUES (:base, :currency, :model, :target_date, :predicted, now())
    ON CONFLICT (base, currency, model, target_date) DO UPDATE SET
        predicted_base_per_unit = EXCLUDED.predicted_base_per_unit, generated_at = now()
    """  # <- fixed: was EXCLUDED.predicted
)


def main() -> int:
    engine = get_engine()
    init_schema(engine)
    base = config.BASE_CURRENCY

    series_by_currency = load_series(engine, base)
    if not series_by_currency:
        log.error("No rates in the database yet. Run `python -m etl.run` first.")
        return 1

    for currency, series in series_by_currency.items():
        frame = make_features(series)
        if len(frame) < MIN_ROWS:
            log.warning("Skipping %s: only %d usable rows (need %d)", currency, len(frame), MIN_ROWS)
            continue

        metrics = evaluate(frame)
        target_date, forecasts = forecast_next(frame)

        with engine.begin() as conn:
            conn.execute(UPSERT_METRICS, [{"base": base, "currency": currency, **m} for m in metrics])
            conn.execute(
                UPSERT_FORECAST,
                [
                    {"base": base, "currency": currency, "model": m, "target_date": target_date.date(), "predicted": v}
                    for m, v in forecasts.items()
                ],
            )

        best = min(metrics, key=lambda m: m["mae"])
        log.info("%s: best model on the held-out period is %s (MAE %.4f)", currency, best["model"], best["mae"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
