"""Feature engineering and anomaly flagging, shared by training and the dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = range(1, 6)
FEATURE_COLUMNS = (
    [f"ret_lag_{k}" for k in LAGS]
    + ["ret_mean_5", "ret_mean_20", "ret_std_5", "ret_std_20", "dist_from_ma_20", "day_of_week"]
)


def make_features(rates: pd.Series) -> pd.DataFrame:
    """Build a modelling frame from a date-indexed series of rates.

    Every feature on row t uses only information available at the close of day t.
    `target` is the log return from t to t+1, so the last row has no target. It is kept
    on purpose: its features are what we use to forecast the next day.
    """
    rates = rates.sort_index().astype(float)
    log_ret = np.log(rates).diff()

    frame = pd.DataFrame({"rate": rates, "ret": log_ret})
    for k in LAGS:
        frame[f"ret_lag_{k}"] = log_ret.shift(k - 1)  # lag 1 = today's return
    frame["ret_mean_5"] = log_ret.rolling(5).mean()
    frame["ret_mean_20"] = log_ret.rolling(20).mean()
    frame["ret_std_5"] = log_ret.rolling(5).std()
    frame["ret_std_20"] = log_ret.rolling(20).std()
    frame["dist_from_ma_20"] = np.log(rates / rates.rolling(20).mean())
    frame["day_of_week"] = rates.index.day_of_week

    frame["target"] = log_ret.shift(-1)

    # Drop warm-up rows where features are undefined. The final row keeps a NaN target.
    return frame.dropna(subset=FEATURE_COLUMNS)


def flag_anomalies(rates: pd.Series, window: int = 60, threshold: float = 3.0) -> pd.DataFrame:
    """Flag days whose return is unusually large compared with the preceding `window` days.

    The rolling std is shifted by one day so a spike is not measured against itself.
    """
    rates = rates.sort_index().astype(float)
    log_ret = np.log(rates).diff()
    prior_std = log_ret.rolling(window, min_periods=window // 2).std().shift(1)
    z = log_ret / prior_std
    out = pd.DataFrame({"rate": rates, "log_return": log_ret, "z_score": z})
    out["is_anomaly"] = out["z_score"].abs() > threshold
    return out
