"""
test_property_divergence_cardinality.py — Property-based tests for divergence cardinality.

Tests Property 6: Divergence Cardinality.

For any price and MACD series, detect_divergences() SHALL return at most one
bullish DivergenceResult and at most one bearish DivergenceResult (never a list
of more than one, never an unexpected type).

**Validates: Requirements 4.5**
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

# Series must be long enough for MACD (≥26 bars) and meaningful divergence search
_price_series_strategy = st.lists(
    _positive_price,
    min_size=60,
    max_size=300,
)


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


# ── Property 6: Divergence Cardinality ────────────────────────────────────────


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_divergence_cardinality_at_most_one_bullish(prices: list[float]) -> None:
    """
    **Property 6a: Divergence Cardinality — At Most One Bullish Result**

    For any price series, detect_divergences() SHALL return at most one bullish
    DivergenceResult (i.e., either None or a single DivergenceResult, never a list).

    **Validates: Requirements 4.5**
    """
    # Feature: us-stock-macd-analyzer, Property 6: Divergence Cardinality
    df = _build_df(prices)
    bullish, _bearish = detect_divergences(df)

    # Must be None or a single DivergenceResult — never a list or other container
    assert bullish is None or isinstance(bullish, DivergenceResult), (
        f"Expected bullish to be None or DivergenceResult, got {type(bullish)!r}"
    )
    # Extra guard: ensure it is not a list (even a single-element list violates cardinality)
    assert not isinstance(bullish, list), (
        "detect_divergences() returned a list for bullish — expected at most one result"
    )


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_divergence_cardinality_at_most_one_bearish(prices: list[float]) -> None:
    """
    **Property 6b: Divergence Cardinality — At Most One Bearish Result**

    For any price series, detect_divergences() SHALL return at most one bearish
    DivergenceResult (i.e., either None or a single DivergenceResult, never a list).

    **Validates: Requirements 4.5**
    """
    # Feature: us-stock-macd-analyzer, Property 6: Divergence Cardinality
    df = _build_df(prices)
    _bullish, bearish = detect_divergences(df)

    assert bearish is None or isinstance(bearish, DivergenceResult), (
        f"Expected bearish to be None or DivergenceResult, got {type(bearish)!r}"
    )
    assert not isinstance(bearish, list), (
        "detect_divergences() returned a list for bearish — expected at most one result"
    )


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_divergence_cardinality_return_tuple(prices: list[float]) -> None:
    """
    **Property 6c: Divergence Cardinality — Return Value Is a 2-Tuple**

    detect_divergences() SHALL always return a 2-tuple (bullish, bearish) where
    each element is either None or a single DivergenceResult.

    **Validates: Requirements 4.5**
    """
    # Feature: us-stock-macd-analyzer, Property 6: Divergence Cardinality
    df = _build_df(prices)
    result = detect_divergences(df)

    assert isinstance(result, tuple) and len(result) == 2, (
        f"detect_divergences() should return a 2-tuple, got {type(result)!r} with value {result!r}"
    )

    bullish, bearish = result

    for name, val in (("bullish", bullish), ("bearish", bearish)):
        assert val is None or isinstance(val, DivergenceResult), (
            f"Element '{name}' must be None or DivergenceResult, got {type(val)!r}"
        )
        assert not isinstance(val, (list, tuple, set)), (
            f"Element '{name}' must be a single result, not a collection"
        )


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_divergence_kind_matches_position(prices: list[float]) -> None:
    """
    **Property 6d: Divergence Kind Matches Position in Tuple**

    When a divergence result is returned, the bullish result (first element)
    SHALL have kind=="bullish" and the bearish result (second element) SHALL
    have kind=="bearish".

    **Validates: Requirements 4.1, 4.2, 4.5**
    """
    # Feature: us-stock-macd-analyzer, Property 6: Divergence Cardinality
    df = _build_df(prices)
    bullish, bearish = detect_divergences(df)

    if bullish is not None:
        assert bullish.kind == "bullish", (
            f"First return value has kind={bullish.kind!r}, expected 'bullish'"
        )

    if bearish is not None:
        assert bearish.kind == "bearish", (
            f"Second return value has kind={bearish.kind!r}, expected 'bearish'"
        )


@given(
    prices=_price_series_strategy,
    lookback=st.integers(min_value=30, max_value=200),
)
@settings(max_examples=100)
def test_divergence_cardinality_with_varying_lookback(
    prices: list[float], lookback: int
) -> None:
    """
    **Property 6e: Divergence Cardinality Holds Across Lookback Values**

    The at-most-one cardinality guarantee SHALL hold for any lookback value.

    **Validates: Requirements 4.4, 4.5**
    """
    # Feature: us-stock-macd-analyzer, Property 6: Divergence Cardinality
    df = _build_df(prices)
    # Clip lookback to the actual DataFrame length to avoid edge-case errors
    effective_lookback = min(lookback, len(df))
    result = detect_divergences(df, lookback=effective_lookback)

    assert isinstance(result, tuple) and len(result) == 2, (
        f"detect_divergences() should return a 2-tuple with lookback={effective_lookback}"
    )
    bullish, bearish = result
    for name, val in (("bullish", bullish), ("bearish", bearish)):
        assert val is None or isinstance(val, DivergenceResult), (
            f"Element '{name}' must be None or DivergenceResult with lookback={effective_lookback}"
        )
