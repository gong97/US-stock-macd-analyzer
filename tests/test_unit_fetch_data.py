"""
Unit tests for fetch_data in us_macd_analyzer.py.

Tests:
  - Returns None when yfinance.download returns an empty DataFrame
  - Returns None when yfinance.download raises an exception

Validates: Requirements 1.4
"""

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
