import pandas as pd
import pytest

from etl.transform import ValidationError, transform

SAMPLE = [
    {"date": "2024-01-15", "base": "ZAR", "quote": "ZAR", "rate": 1.0},
    {"date": "2024-01-15", "base": "ZAR", "quote": "USD", "rate": 0.05},
    {"date": "2024-01-15", "base": "ZAR", "quote": "EUR", "rate": 0.04},
    {"date": "2024-01-16", "base": "ZAR", "quote": "USD", "rate": 0.0505},
]


def test_drops_identity_rows_and_inverts_rate():
    df = transform(SAMPLE, "ZAR")
    assert "ZAR" not in set(df["currency"])
    usd = df[(df["currency"] == "USD") & (df["rate_date"] == pd.Timestamp("2024-01-15"))]
    assert usd["base_per_unit"].iloc[0] == pytest.approx(20.0)


def test_output_is_sorted_and_deduplicated():
    records = SAMPLE + [{"date": "2024-01-15", "base": "ZAR", "quote": "USD", "rate": 0.0501}]
    df = transform(records, "ZAR")
    usd = df[df["currency"] == "USD"]
    assert len(usd) == 2
    assert usd["rate_date"].is_monotonic_increasing
    # the later duplicate wins
    assert usd.iloc[0]["rate"] == pytest.approx(0.0501)


def test_empty_input_returns_empty_frame_with_columns():
    df = transform([], "ZAR")
    assert df.empty
    assert list(df.columns) == ["rate_date", "base", "currency", "rate", "base_per_unit"]


def test_missing_fields_raise():
    with pytest.raises(ValidationError):
        transform([{"date": "2024-01-15", "base": "ZAR", "quote": "USD"}], "ZAR")


def test_wrong_base_raises():
    with pytest.raises(ValidationError):
        transform([{"date": "2024-01-15", "base": "EUR", "quote": "USD", "rate": 1.1}], "ZAR")


@pytest.mark.parametrize("bad_rate", [0, -1, None, float("inf")])
def test_bad_rates_raise(bad_rate):
    with pytest.raises(ValidationError):
        transform([{"date": "2024-01-15", "base": "ZAR", "quote": "USD", "rate": bad_rate}], "ZAR")


def test_unparseable_date_raises():
    with pytest.raises(ValidationError):
        transform([{"date": "not-a-date", "base": "ZAR", "quote": "USD", "rate": 0.05}], "ZAR")
