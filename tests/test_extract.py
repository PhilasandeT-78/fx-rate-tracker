from datetime import date

import pytest

from etl.extract import date_chunks, extract, fetch_chunk


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.response


def test_date_chunks_cover_range_without_overlap():
    chunks = list(date_chunks(date(2020, 1, 1), date(2022, 6, 30), days=365))
    assert chunks[0][0] == date(2020, 1, 1)
    assert chunks[-1][1] == date(2022, 6, 30)
    for (_, prev_end), (next_start, _) in zip(chunks, chunks[1:]):
        assert (next_start - prev_end).days == 1


def test_fetch_chunk_returns_records_and_sends_expected_params():
    records = [{"date": "2024-01-15", "base": "ZAR", "quote": "USD", "rate": 0.05}]
    session = FakeSession(FakeResponse(200, records))
    assert fetch_chunk(session, date(2024, 1, 15), date(2024, 1, 15)) == records
    _, params = session.calls[0]
    assert params["from"] == "2024-01-15" and params["to"] == "2024-01-15"
    assert "base" in params and "quotes" in params


def test_404_means_no_data_not_an_error():
    session = FakeSession(FakeResponse(404, {"message": "not found"}))
    assert fetch_chunk(session, date(2024, 1, 13), date(2024, 1, 14)) == []


def test_unexpected_shape_raises():
    session = FakeSession(FakeResponse(200, {"rates": {}}))
    with pytest.raises(ValueError):
        fetch_chunk(session, date(2024, 1, 15), date(2024, 1, 15))


def test_extract_returns_one_chunk_per_window():
    session = FakeSession(FakeResponse(200, []))
    chunks = extract(date(2020, 1, 1), date(2021, 12, 31), session=session)
    assert len(chunks) == len(session.calls) == 3
