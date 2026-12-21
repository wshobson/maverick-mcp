"""Tests for maverick.platform.serde."""

from contextlib import nullcontext
from datetime import UTC, datetime
from typing import cast

import numpy as np
import pandas as pd
import pytest

from maverick.platform.serde import deserialize, ensure_timezone_naive, serialize


def _ohlcv() -> pd.DataFrame:
    idx = pd.date_range("2026-01-02", periods=5, freq="D", name="date")
    return pd.DataFrame(
        {
            "Open": np.linspace(10, 14, 5),
            "Close": np.linspace(10.5, 14.5, 5),
            "Volume": np.arange(5, dtype=np.int64) * 1000,
        },
        index=idx,
    )


def test_dataframe_round_trip_preserves_everything():
    df = _ohlcv()
    result = deserialize(serialize(df))
    pd.testing.assert_frame_equal(result, df)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("json_fallback", [False, True])
@pytest.mark.filterwarnings("error:.*infer_freq.*")
def test_frequency_round_trip(monkeypatch, legacy, json_fallback):
    df = _ohlcv()
    if json_fallback:
        df["as_of"] = pd.date_range("2026-02-01", periods=5, freq="D")
    payload = serialize(df)
    calls = []

    def option_context(name, value):
        assert (name, value) == ("future.infer_freq_returns_offset", True)
        calls.append(name)
        if legacy:
            raise pd.errors.OptionError(name)
        return nullcontext()

    monkeypatch.setattr("maverick.platform.serde.pd.option_context", option_context)
    monkeypatch.setattr(
        pd, "infer_freq", lambda index: "D" if legacy else pd.offsets.Day()
    )
    result = deserialize(payload)
    assert calls
    assert result.index.freq == pd.offsets.Day()
    assert list(result.index) == list(df.index)


def test_dataframe_payload_is_compressed():
    df = pd.concat([_ohlcv()] * 200)
    payload = serialize(df)
    assert len(payload) < df.memory_usage(deep=True).sum()


def test_dict_of_dataframes_round_trip():
    data = {"AAPL": _ohlcv(), "MSFT": _ohlcv() * 2}
    result = deserialize(serialize(data))
    assert set(result) == {"AAPL", "MSFT"}
    pd.testing.assert_frame_equal(result["AAPL"], data["AAPL"])


def test_plain_structures_round_trip():
    value = {"a": [1, 2, 3], "b": "text", "c": {"nested": True}, "d": 1.5}
    assert deserialize(serialize(value)) == value


def test_json_fallback_types():
    stamp = datetime(2026, 7, 18, 12, 0, tzinfo=UTC)
    value = {"when": stamp, "tags": {"x", "y"}, "series": pd.Series([1, 2, 3])}
    result = deserialize(serialize(value))
    assert "2026-07-18" in str(result["when"])
    assert sorted(result["tags"]) == ["x", "y"]
    assert list(result["series"]) == [1, 2, 3]


def test_timezone_aware_index_normalized():
    df = _ohlcv()
    df.index = cast(pd.DatetimeIndex, df.index).tz_localize("US/Eastern")
    naive = ensure_timezone_naive(df)
    assert cast(pd.DatetimeIndex, naive.index).tz is None
    round_tripped = deserialize(serialize(df))
    assert round_tripped.index.tz is None


def test_corrupted_zlib_payload_raises_value_error():
    # Valid zlib header (CMF 0x78 with a checksum-valid FLG byte) followed
    # by bytes that are neither real zlib, msgpack, nor JSON.
    payload = bytes([0x78, 0x9C]) + b"not-real-zlib-body-\xff\x00garbage"
    with pytest.raises(ValueError):
        deserialize(payload)


def test_dataframe_with_datetime_column_round_trips():
    df = _ohlcv()
    df["as_of"] = pd.date_range("2026-02-01", periods=5, freq="D")
    result = deserialize(serialize(df))
    assert list(result["as_of"]) == list(df["as_of"])
    assert list(result["Open"]) == list(df["Open"])
