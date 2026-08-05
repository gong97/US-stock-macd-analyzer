"""
test_property_earnings_warning_window.py - Property tests for earnings warnings.

Tests Property 17: Earnings Warning Window.

For any analysis date, earnings date, and warning window, check_earnings_warning()
SHALL return True iff the absolute date distance is within the configured window.

Validates: Requirements 14.2, 14.4
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from types import ModuleType
from unittest.mock import MagicMock, patch

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import check_earnings_warning


def _mock_yfinance(calendar: object) -> ModuleType:
    """Create a minimal yfinance module mock with Ticker(...).calendar."""
    ticker_instance = MagicMock()
    ticker_instance.calendar = calendar

    yf_mock = MagicMock(name="yfinance")
    yf_mock.Ticker.return_value = ticker_instance
    return yf_mock


@given(
    analysis_date=st.dates(min_value=date(2024, 1, 1), max_value=date(2026, 12, 31)),
    earnings_offset=st.integers(min_value=-30, max_value=30),
    window_days=st.integers(min_value=1, max_value=14),
)
@settings(max_examples=100)
def test_earnings_warning_window(
    analysis_date: date,
    earnings_offset: int,
    window_days: int,
) -> None:
    """
    Property 17: Earnings Warning Window.

    The warning flag is true exactly when the earnings date is within
    window_days calendar days before or after the analysis date.
    """
    earnings_date = analysis_date + timedelta(days=earnings_offset)
    calendar = pd.DataFrame([[None]], columns=[pd.Timestamp(earnings_date)])
    yf_mock = _mock_yfinance(calendar)

    with patch.dict(sys.modules, {"yfinance": yf_mock}), patch.dict(
        "os.environ",
        {"EARNINGS_WINDOW_DAYS": str(window_days)},
        clear=False,
    ):
        actual = check_earnings_warning("AAPL", analysis_date)

    expected = abs(earnings_offset) <= window_days
    assert actual == expected


def test_earnings_warning_returns_false_when_calendar_missing() -> None:
    """No yfinance calendar data should produce False without raising."""
    yf_mock = _mock_yfinance(None)

    with patch.dict(sys.modules, {"yfinance": yf_mock}):
        assert check_earnings_warning("SPY", date(2026, 1, 15)) is False


def test_earnings_warning_returns_false_when_yfinance_raises() -> None:
    """Calendar lookup exceptions should produce False without raising."""
    yf_mock = MagicMock(name="yfinance")
    yf_mock.Ticker.side_effect = RuntimeError("calendar unavailable")

    with patch.dict(sys.modules, {"yfinance": yf_mock}):
        assert check_earnings_warning("AAPL", date(2026, 1, 15)) is False
