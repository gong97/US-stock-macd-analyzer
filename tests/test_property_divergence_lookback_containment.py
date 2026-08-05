"""
test_property_divergence_lookback_containment.py — Property tests for lookback containment.

Tests Property 7: Divergence Lookback Containment.

For any price and MACD series and lookback value L, all detected divergences
SHALL have both price extrema within the last L bars of the series.

**Validates: Requirements 4.4**
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import DivergenceResult, compute_indicators, detect_divergences

# ── Strategies ────────────────────────────────────────────────────────────────

_positive_price = st.floats(
    min_value=1.0,
    max_value=500.0,
    allow_nan=False,
    allow_infinity=False,
)

# Use a wider range of series lengths to exercise the lookback boundary
_price_series_strategy = st.lists(
    _positive_price,
    min_size=60,
    max_size=300,
)

# Lookback values from a small window up to the full series length
_lookback_strategy = st.integers(min_value=30, max_value=200)


def _build_df(prices: list[float]) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame and compute indicators."""
    n = len(prices)
    prices_arr = np.array(prices, dtype=float)
    index = pd.date_range(start="2020-01-02", periods=n, freq="B", name="date")
    df = pd.DataFrame(
        {
            "open": prices_arr * 0.99,
            "high": prices_arr * 1.01,
            "low": prices_arr * 0.98,
            "close": prices_arr,
            "volume": np.ones(n) * 1_000_000,
        },
        index=index,
    )
    return compute_indicators(df)


# ── Property 7: Divergence Lookback Containment ────────────────────────────────


@given(
    prices=_price_series_strategy,
    lookback=_lookback_strategy,
)
@settings(max_examples=100)
def test_bullish_price_extrema_within_lookback(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 7a: Bullish Divergence Price Extrema Within Lookback**

    When a bullish divergence is detected, both price extrema indices SHALL be
    within the last ``lookback`` bars of the series (i.e., index ≥ len(df) - lookback).

    **Validates: Requirements 4.4**
    """
    # Feature: us-stock-macd-analyzer, Property 7: Divergence Lookback Containment
    df = _build_df(prices)
    n = len(df)
    effective_lookback = min(lookback, n)
    start_pos = max(0, n - effective_lookback)

    bullish, _bearish = detect_divergences(df, lookback=effective_lookback)

    if bullish is not None:
        assert bullish.price_idx_1 >= start_pos, (
            f"Bullish price_idx_1={bullish.price_idx_1} is before the lookback window "
            f"start_pos={start_pos} (n={n}, lookback={effective_lookback})"
        )
        assert bullish.price_idx_2 >= start_pos, (
            f"Bullish price_idx_2={bullish.price_idx_2} is before the lookback window "
            f"start_pos={start_pos} (n={n}, lookback={effective_lookback})"
        )
        # Both extrema must be valid absolute bar indices within the DataFrame
        assert 0 <= bullish.price_idx_1 < n, (
            f"Bullish price_idx_1={bullish.price_idx_1} out of range [0, {n})"
        )
        assert 0 <= bullish.price_idx_2 < n, (
            f"Bullish price_idx_2={bullish.price_idx_2} out of range [0, {n})"
        )


@given(
    prices=_price_series_strategy,
    lookback=_lookback_strategy,
)
@settings(max_examples=100)
def test_bearish_price_extrema_within_lookback(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 7b: Bearish Divergence Price Extrema Within Lookback**

    When a bearish divergence is detected, both price extrema indices SHALL be
    within the last ``lookback`` bars of the series.

    **Validates: Requirements 4.4**
    """
    # Feature: us-stock-macd-analyzer, Property 7: Divergence Lookback Containment
    df = _build_df(prices)
    n = len(df)
    effective_lookback = min(lookback, n)
    start_pos = max(0, n - effective_lookback)

    _bullish, bearish = detect_divergences(df, lookback=effective_lookback)

    if bearish is not None:
        assert bearish.price_idx_1 >= start_pos, (
            f"Bearish price_idx_1={bearish.price_idx_1} is before the lookback window "
            f"start_pos={start_pos} (n={n}, lookback={effective_lookback})"
        )
        assert bearish.price_idx_2 >= start_pos, (
            f"Bearish price_idx_2={bearish.price_idx_2} is before the lookback window "
            f"start_pos={start_pos} (n={n}, lookback={effective_lookback})"
        )
        assert 0 <= bearish.price_idx_1 < n, (
            f"Bearish price_idx_1={bearish.price_idx_1} out of range [0, {n})"
        )
        assert 0 <= bearish.price_idx_2 < n, (
            f"Bearish price_idx_2={bearish.price_idx_2} out of range [0, {n})"
        )


@given(
    prices=_price_series_strategy,
    lookback=_lookback_strategy,
)
@settings(max_examples=100)
def test_macd_extrema_indices_valid(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 7c: MACD Extrema Indices Are Valid Bar Indices**

    All MACD extrema indices in any returned DivergenceResult SHALL be valid
    bar indices within the DataFrame (i.e., in the range [0, len(df))).

    **Validates: Requirements 4.3, 4.4**
    """
    # Feature: us-stock-macd-analyzer, Property 7: Divergence Lookback Containment
    df = _build_df(prices)
    n = len(df)
    effective_lookback = min(lookback, n)

    bullish, bearish = detect_divergences(df, lookback=effective_lookback)

    for name, div in (("bullish", bullish), ("bearish", bearish)):
        if div is not None:
            assert 0 <= div.macd_idx_1 < n, (
                f"{name} macd_idx_1={div.macd_idx_1} out of range [0, {n})"
            )
            assert 0 <= div.macd_idx_2 < n, (
                f"{name} macd_idx_2={div.macd_idx_2} out of range [0, {n})"
            )


@given(
    prices=_price_series_strategy,
    lookback=_lookback_strategy,
)
@settings(max_examples=100)
def test_extrema_ordering_earlier_before_later(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 7d: Earlier Extremum Has Smaller Index Than Later Extremum**

    For any detected divergence, price_idx_1 SHALL be strictly less than
    price_idx_2 (the first extremum comes before the second in time).

    **Validates: Requirements 4.1, 4.2, 4.4**
    """
    # Feature: us-stock-macd-analyzer, Property 7: Divergence Lookback Containment
    df = _build_df(prices)
    effective_lookback = min(lookback, len(df))

    bullish, bearish = detect_divergences(df, lookback=effective_lookback)

    for name, div in (("bullish", bullish), ("bearish", bearish)):
        if div is not None:
            assert div.price_idx_1 < div.price_idx_2, (
                f"{name} divergence has price_idx_1={div.price_idx_1} >= "
                f"price_idx_2={div.price_idx_2}; earlier extremum must come first"
            )


@given(
    prices=_price_series_strategy,
    lookback=_lookback_strategy,
)
@settings(max_examples=100)
def test_lookback_containment_full_combined(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 7 (combined): All Divergence Extrema Are Within the Lookback Window**

    For any valid input, every index in every returned DivergenceResult SHALL
    be contained within the last ``lookback`` bars of the series.

    **Validates: Requirements 4.4**
    """
    # Feature: us-stock-macd-analyzer, Property 7: Divergence Lookback Containment
    df = _build_df(prices)
    n = len(df)
    effective_lookback = min(lookback, n)
    start_pos = max(0, n - effective_lookback)

    bullish, bearish = detect_divergences(df, lookback=effective_lookback)

    for name, div in (("bullish", bullish), ("bearish", bearish)):
        if div is None:
            continue
        for attr in ("price_idx_1", "price_idx_2", "macd_idx_1", "macd_idx_2"):
            idx = getattr(div, attr)
            assert start_pos <= idx < n, (
                f"{name}.{attr}={idx} is outside lookback window "
                f"[{start_pos}, {n}) with lookback={effective_lookback}"
            )
