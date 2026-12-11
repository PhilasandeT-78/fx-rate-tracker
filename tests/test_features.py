import numpy as np
import pandas as pd
import pytest

from ml.features import FEATURE_COLUMNS, flag_anomalies, make_features


def _series(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.Series(18 * np.exp(np.cumsum(rng.normal(0, 0.006, n))), index=idx)


def test_features_do_not_use_future_data():
    s = _series()
    base = make_features(s)

    changed = s.copy()
    changed.iloc[-1] *= 1.10  # alter only the final day
    after = make_features(changed)

    # Every feature on every row before the last must be identical.
    pd.testing.assert_frame_equal(base[FEATURE_COLUMNS].iloc[:-1], after[FEATURE_COLUMNS].iloc[:-1])


def test_last_row_has_features_but_no_target():
    frame = make_features(_series())
    assert frame["target"].iloc[-1] != frame["target"].iloc[-1]  # NaN
    assert frame[FEATURE_COLUMNS].iloc[-1].notna().all()


def test_target_is_next_day_log_return():
    s = _series()
    frame = make_features(s)
    t = frame.index[10]
    nxt = s.index[s.index.get_loc(t) + 1]
    assert frame.loc[t, "target"] == pytest.approx(np.log(s[nxt] / s[t]))


def test_flag_anomalies_catches_a_spike():
    s = _series()
    s.iloc[200:] *= 1.15  # a 15% one-day jump, far outside a ~0.6% daily norm
    out = flag_anomalies(s)
    assert out["is_anomaly"].iloc[200]
    assert out["is_anomaly"].sum() <= 5
