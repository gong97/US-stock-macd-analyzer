"""
test_unit_ticker_parsing.py — Unit tests for ticker validation and file parsing.

Covers:
  - Major US ETFs (SPY, QQQ, DIA, IWM, GLD, TLT, VIX) are accepted by is_valid_ticker()
  - Lines starting with # are skipped by parse_ticker_file()
  - Empty lines are skipped by parse_ticker_file()

**Validates: Requirements 2.2, 2.5**
"""

from __future__ import annotations

import pytest

from us_macd_analyzer import is_valid_ticker, parse_ticker_file


# ── Major ETF acceptance (Requirement 2.2) ────────────────────────────────────


MAJOR_ETFS = ["SPY", "QQQ", "DIA", "IWM", "GLD", "TLT", "VIX"]


@pytest.mark.parametrize("ticker", MAJOR_ETFS)
def test_major_etfs_are_valid(ticker: str) -> None:
    """Major US ETF and index tickers SHALL be accepted by is_valid_ticker().

    Validates: Requirement 2.2
    """
    assert is_valid_ticker(ticker), (
        f"is_valid_ticker({ticker!r}) returned False — major ETF should be accepted"
    )


# ── Comment line skipping (Requirement 2.5) ───────────────────────────────────


def test_comment_lines_are_skipped() -> None:
    """Lines starting with # SHALL be skipped by parse_ticker_file().

    Validates: Requirement 2.5
    """
    content = "# This is a comment\nAAPL\t Apple Inc.\n# Another comment\nMSFT\tMicrosoft"
    result = parse_ticker_file(content)
    tickers = [t for t, _ in result]
    assert "AAPL" in tickers
    assert "MSFT" in tickers
    # No comment text should appear as a ticker
    assert len(result) == 2


def test_comment_line_at_start_is_skipped() -> None:
    """A comment line at the very start of the file SHALL be skipped.

    Validates: Requirement 2.5
    """
    content = "# Header comment\nSPY\tSPDR S&P 500 ETF"
    result = parse_ticker_file(content)
    assert result == [("SPY", "SPDR S&P 500 ETF")]


def test_comment_line_at_end_is_skipped() -> None:
    """A comment line at the end of the file SHALL be skipped.

    Validates: Requirement 2.5
    """
    content = "QQQ\tInvesco QQQ\n# trailing comment"
    result = parse_ticker_file(content)
    assert result == [("QQQ", "Invesco QQQ")]


def test_only_comment_lines_returns_empty() -> None:
    """A file containing only comment lines SHALL produce an empty result.

    Validates: Requirement 2.5
    """
    content = "# comment one\n# comment two\n# comment three"
    result = parse_ticker_file(content)
    assert result == []


def test_inline_hash_not_treated_as_comment() -> None:
    """A # that does NOT start the line is part of the ticker/name, not a comment.

    The spec says lines *beginning* with # are skipped; a hash mid-line is not
    a comment delimiter.  However, such a ticker would fail TICKER_PATTERN and
    be dropped — the important thing is the line is not silently treated as a
    comment.

    Validates: Requirement 2.5
    """
    # "SPY # note" — the ticker part is "SPY" (before the tab), which is valid
    content = "SPY\tS&P 500 # note"
    result = parse_ticker_file(content)
    assert result == [("SPY", "S&P 500 # note")]


# ── Empty line skipping (Requirement 2.5) ─────────────────────────────────────


def test_empty_lines_are_skipped() -> None:
    """Empty lines SHALL be skipped by parse_ticker_file().

    Validates: Requirement 2.5
    """
    content = "\nAAPL\tApple Inc.\n\nMSFT\tMicrosoft\n"
    result = parse_ticker_file(content)
    tickers = [t for t, _ in result]
    assert tickers == ["AAPL", "MSFT"]


def test_whitespace_only_lines_are_skipped() -> None:
    """Lines containing only whitespace SHALL be treated as empty and skipped.

    Validates: Requirement 2.5
    """
    content = "   \nSPY\tSPDR S&P 500\n\t\nQQQ\tInvesco QQQ\n   "
    result = parse_ticker_file(content)
    tickers = [t for t, _ in result]
    assert tickers == ["SPY", "QQQ"]


def test_all_empty_lines_returns_empty() -> None:
    """A file containing only empty lines SHALL produce an empty result.

    Validates: Requirement 2.5
    """
    content = "\n\n\n"
    result = parse_ticker_file(content)
    assert result == []


def test_empty_string_returns_empty() -> None:
    """An empty string input SHALL produce an empty result.

    Validates: Requirement 2.5
    """
    result = parse_ticker_file("")
    assert result == []


# ── Combined: comments, empty lines, and valid tickers together ───────────────


def test_mixed_content_parses_correctly() -> None:
    """A realistic ticker file with comments, empty lines, and valid tickers
    SHALL return only the valid tickers in order.

    Validates: Requirements 2.2, 2.5
    """
    content = (
        "# US Stock MACD Analyzer — Default Ticker List\n"
        "# Format: TICKER<TAB>Full Name\n"
        "\n"
        "# ETFs / Indices\n"
        "SPY\tSPDR S&P 500 ETF Trust\n"
        "QQQ\tInvesco QQQ Trust\n"
        "\n"
        "# Large-Cap Stocks\n"
        "AAPL\tApple Inc.\n"
        "MSFT\tMicrosoft Corporation\n"
    )
    result = parse_ticker_file(content)
    tickers = [t for t, _ in result]
    assert tickers == ["SPY", "QQQ", "AAPL", "MSFT"]
