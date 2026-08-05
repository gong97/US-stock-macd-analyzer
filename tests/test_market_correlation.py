"""Tests for beta / R-squared / excess-return computation against a benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us_market_correlation import (
    compute_market_correlation,
    format_market_correlation,
    summarize_market_correlation,
)


def _frame(values: list[float], start: str = "2026-01-01") -> pd.DataFrame:
    index = pd.bdate_range(start=start, periods=len(values), name="date")
    return pd.DataFrame({"close": values}, index=index)


def _index_frame(n: int = 120, start: str = "2026-01-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.01, n)
    prices = 100.0 * np.cumprod(1.0 + returns)
    return _frame(list(prices), start=start)


def test_beta_of_exact_multiple_is_recovered() -> None:
    """A stock whose returns are exactly 2x the index must show beta ~2, R2 ~1."""
    index_df = _index_frame()
    index_returns = index_df["close"].pct_change().fillna(0.0)
    stock_prices = 50.0 * np.cumprod(1.0 + 2.0 * index_returns.to_numpy())
    stock_df = _frame(list(stock_prices))

    result = compute_market_correlation(stock_df, index_df)

    assert result is not None
    assert result["beta"] == pytest.approx(2.0, abs=0.05)
    assert result["r2"] == pytest.approx(1.0, abs=0.01)


def test_identical_series_gives_beta_one() -> None:
    index_df = _index_frame()
    result = compute_market_correlation(index_df.copy(), index_df)

    assert result is not None
    assert result["beta"] == pytest.approx(1.0, abs=1e-6)
    assert result["r2"] == pytest.approx(1.0, abs=1e-6)
    # Same series on both sides leaves nothing unexplained.
    assert result["excess_return"] == pytest.approx(0.0, abs=1e-6)


def test_r2_stays_within_unit_interval() -> None:
    """Floating-point error must never push R2 outside [0, 1]."""
    rng = np.random.default_rng(7)
    index_df = _index_frame(seed=3)
    stock_df = _frame(list(100.0 * np.cumprod(1.0 + rng.normal(0, 0.02, 120))))

    result = compute_market_correlation(stock_df, index_df)

    assert result is not None
    assert 0.0 <= result["r2"] <= 1.0


def test_returns_none_when_history_too_short() -> None:
    short = _frame([100.0, 101.0, 102.0])
    assert compute_market_correlation(short, short) is None


def test_returns_none_for_flat_benchmark() -> None:
    """A benchmark with zero variance leaves beta undefined."""
    flat_index = _frame([100.0] * 120)
    stock_df = _index_frame(seed=5)
    assert compute_market_correlation(stock_df, flat_index) is None


def test_returns_none_without_datetime_index() -> None:
    """Positional alignment is refused: gaps would silently mismatch bars."""
    index_df = _index_frame()
    stock_df = index_df.reset_index(drop=True)
    assert compute_market_correlation(stock_df, index_df) is None


def test_aligns_on_dates_ignoring_non_overlapping_bars() -> None:
    """Extra history on one side must not shift the pairing."""
    index_df = _index_frame(n=150, start="2025-06-02", seed=11)
    stock_df = index_df.iloc[40:].copy()

    result = compute_market_correlation(stock_df, index_df)

    assert result is not None
    assert result["beta"] == pytest.approx(1.0, abs=1e-6)


def test_tz_aware_and_naive_indexes_still_align() -> None:
    index_df = _index_frame()
    stock_df = index_df.copy()
    stock_df.index = stock_df.index.tz_localize("UTC")

    result = compute_market_correlation(stock_df, index_df)

    assert result is not None
    assert result["beta"] == pytest.approx(1.0, abs=1e-6)


def test_summarize_averages_only_available_entries() -> None:
    results = [
        {"market_corr": {"beta": 1.0, "r2": 0.5}},
        {"market_corr": {"beta": 2.0, "r2": 0.7}},
        {"market_corr": None},
        {},
    ]

    summary = summarize_market_correlation(results)

    assert summary == {"count": 2, "avg_beta": 1.5, "avg_r2": pytest.approx(0.6)}


def test_summarize_returns_none_when_nothing_available() -> None:
    assert summarize_market_correlation([{"market_corr": None}]) is None
    assert summarize_market_correlation([]) is None


def test_format_includes_excess_r2_and_beta() -> None:
    text = format_market_correlation(
        {"beta": 0.47, "r2": 0.18, "excess_return": 0.093, "bars": 60}
    )
    assert text == "+9.3%(R2 18 b0.47)"


def test_format_without_excess_return_keeps_detail() -> None:
    text = format_market_correlation({"beta": 1.2, "r2": 0.55, "excess_return": None})
    assert text == "R2 55 b1.20"


def test_format_handles_missing_data() -> None:
    assert format_market_correlation(None) == "N/A"
    assert format_market_correlation({"r2": None}) == "N/A"
    assert format_market_correlation({"r2": float("nan")}) == "N/A"
