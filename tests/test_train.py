import numpy as np
import pandas as pd

from ml.features import make_features
from ml.train import evaluate, forecast_next


def _frame(n=600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    s = pd.Series(17 * np.exp(np.cumsum(rng.normal(0, 0.006, n))), index=idx)
    return make_features(s)


def test_evaluate_scores_every_model_on_a_later_period():
    frame = _frame()
    results = evaluate(frame)
    assert {r["model"] for r in results} == {"naive", "ridge", "gradient_boosting"}
    assert all(r["mae"] > 0 and r["rmse"] >= r["mae"] for r in results)

    # The test window must come after the training window.
    labelled = frame.dropna(subset=["target"])
    assert results[0]["test_start"] > labelled.index[int(len(labelled) * 0.5)].date()
    assert results[0]["test_end"] == labelled.index[-1].date()


def test_naive_has_no_directional_accuracy_but_models_do():
    results = {r["model"]: r for r in evaluate(_frame())}
    assert results["naive"]["directional_accuracy"] is None
    assert 0 <= results["ridge"]["directional_accuracy"] <= 1


def test_forecast_targets_next_business_day():
    frame = _frame()
    target_date, forecasts = forecast_next(frame)
    assert target_date > frame.index[-1]
    assert target_date.day_of_week < 5
    assert forecasts["naive"] == frame["rate"].iloc[-1]
    # predictions should be in the same ballpark as the latest rate
    assert all(abs(v / forecasts["naive"] - 1) < 0.1 for v in forecasts.values())
