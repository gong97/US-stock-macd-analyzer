"""
Unit tests for fetch_data in us_macd_analyzer.py.

Tests:
  - Returns None when yfinance.download returns an empty DataFrame
  - Returns None when yfinance.download raises an exception

Validates: Requirements 1.4
"""

import os
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from us_macd_analyzer import fetch_data


def _make_yfinance_mock(download_return=None, download_side_effect=None) -> ModuleType:
    """Create a minimal yfinance mock module with a configurable download function."""
    yf_mock = MagicMock(name="yfinance")
    if download_side_effect is not None:
        yf_mock.download.side_effect = download_side_effect
    else:
        yf_mock.download.return_value = download_return
    return yf_mock


class TestFetchDataEmptyResponse:
    """fetch_data returns None when yfinance returns an empty DataFrame."""

    def test_returns_none_on_empty_dataframe(self) -> None:
        """When yfinance.download returns an empty DataFrame, fetch_data returns None."""
        yf_mock = _make_yfinance_mock(download_return=pd.DataFrame())

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            result = fetch_data("AAPL", period=300)

        assert result is None

    def test_returns_none_on_empty_dataframe_any_ticker(self) -> None:
        """Empty DataFrame response yields None regardless of the ticker symbol."""
        yf_mock = _make_yfinance_mock(download_return=pd.DataFrame())

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            result = fetch_data("SPY", period=100)

        assert result is None


class TestFetchDataException:
    """fetch_data returns None when yfinance raises an exception."""

    def test_returns_none_on_generic_exception(self) -> None:
        """When yfinance.download raises Exception, fetch_data returns None."""
        yf_mock = _make_yfinance_mock(download_side_effect=Exception("network error"))

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            result = fetch_data("AAPL", period=300)

        assert result is None

    def test_returns_none_on_value_error(self) -> None:
        """When yfinance.download raises ValueError, fetch_data returns None."""
        yf_mock = _make_yfinance_mock(download_side_effect=ValueError("invalid ticker"))

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            result = fetch_data("INVALID", period=300)

        assert result is None

    def test_returns_none_on_connection_error(self) -> None:
        """When yfinance.download raises ConnectionError, fetch_data returns None."""
        yf_mock = _make_yfinance_mock(download_side_effect=ConnectionError("timeout"))

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            result = fetch_data("MSFT", period=300)

        assert result is None


class TestFetchDataDropsRowsWithoutClose:
    """Yahoo can return the latest session with no close yet (2026-10-19, 'close nan' in the report)."""

    def test_trailing_nan_close_row_is_dropped(self) -> None:
        idx = pd.to_datetime(["2026-10-16", "2026-10-19"])
        raw = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0],
                            "Close": [343.46, float("nan")], "Volume": [10, 0]}, index=idx)
        with patch.dict(sys.modules, {"yfinance": _make_yfinance_mock(download_return=raw)}):
            result = fetch_data("AAPL", period=300)
        assert list(result.index) == [pd.Timestamp("2026-10-16")]
        assert result["close"].iloc[-1] == 343.46

    def test_all_nan_close_returns_none(self) -> None:
        raw = pd.DataFrame({"Close": [float("nan")]}, index=pd.to_datetime(["2026-10-19"]))
        with patch.dict(sys.modules, {"yfinance": _make_yfinance_mock(download_return=raw)}):
            assert fetch_data("AAPL", period=300) is None


class TestYfinanceCacheLocation:
    """fetch_data points yfinance's cache at a directory through the one API yfinance has."""

    def test_cache_dir_is_passed_to_set_tz_cache_location(self, tmp_path) -> None:
        yf_mock = _make_yfinance_mock(download_return=pd.DataFrame())
        cache_dir = str(tmp_path / "yf-cache")

        with patch.dict(sys.modules, {"yfinance": yf_mock}):
            fetch_data("AAPL", period=300, cache_dir=cache_dir)

        yf_mock.set_tz_cache_location.assert_called_once_with(cache_dir)
        assert os.path.isdir(cache_dir)


def test_yfinance_quiet_switch_is_per_thread() -> None:
    """Muting yfinance in one thread must not mute it in another (a process-wide level did)."""
    import logging
    import threading

    from us_macd_analyzer import _YF_QUIET

    record = logging.LogRecord("yfinance", logging.ERROR, __file__, 1, "404", None, None)
    seen: dict[str, bool] = {}

    _YF_QUIET.active = True
    try:
        assert _YF_QUIET.filter(record) is False
        other = threading.Thread(target=lambda: seen.update(other=_YF_QUIET.filter(record)))
        other.start()
        other.join()
    finally:
        _YF_QUIET.active = False

    assert seen["other"] is True
    assert _YF_QUIET.filter(record) is True
