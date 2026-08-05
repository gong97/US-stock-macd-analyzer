"""
test_property_rsi_bounds_warmup.py — Property-based tests for RSI bounds and warmup.

Tests Property 3: RSI Bounds and Warmup.

For any closing price series of length N ≥ 14, the computed RSI SHALL satisfy:
  (a) the first 14 values are NaN (warmup mask), and
  (b) all remaining values are in the range [0, 100].

**Validates: Requirements 3.4, 3.5**
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import compute_indicators

# ── Strategies ────────────────────────────────────────────────────────────────

# Strategy: generate a list of positive floats of length ≥ 14.
# Prices are constrained to a realistic range (0.01 – 10_000) to avoid
# degenerate edge cases (e.g., all-zero prices causing division by zero in RS).
_positive_price = st.floats(
    min_value=0.01,
    max_value=10_000.0,
    allow_nan=False,
    allow_infinity=False,
)

_price_series_strategy = st.lists(
    _positive_price,
    min_size=14,
    max_size=300,
)


def _build_df(prices: list[float]) -> pd.DataFrame:
    """Build a minimal DataFrame with a ``close`` column and DatetimeIndex named ``date``."""
    n = len(prices)
    index = pd.date_range(start="2020-01-02", periods=n, freq="B", name="date")
    return pd.DataFrame({"close": prices}, index=index)


# ── Property 3: RSI Bounds and Warmup ─────────────────────────────────────────


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_rsi_warmup_first_14_are_nan(prices: list[float]) -> None:
    """
    **Property 3a: RSI Warmup — First 14 Values Are NaN**

    For any closing price series of length N ≥ 14, the first 14 RSI values
    SHALL be NaN to avoid look-ahead bias.

    **Validates: Requirements 3.5**
    """
    df = _build_df(prices)
    result = compute_indicators(df)
    rsi = result["rsi"]

    for i in range(14):
        assert math.isnan(rsi.iloc[i]), (
            f"RSI at index {i} should be NaN (warmup), got {rsi.iloc[i]!r} "
            f"(series length={len(prices)})"
        )


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_rsi_remaining_values_in_bounds(prices: list[float]) -> None:
    """
    **Property 3b: RSI Bounds — All Non-NaN Values Are in [0, 100]**

    For any closing price series of length N ≥ 14, all RSI values after the
    14-bar warmup period SHALL be in the range [0, 100].

    **Validates: Requirements 3.4**
    """
    df = _build_df(prices)
    result = compute_indicators(df)
    rsi = result["rsi"]

    # Only check values after the warmup window
    post_warmup = rsi.iloc[14:]
    non_nan_values = post_warmup.dropna()

    for idx, val in non_nan_values.items():
        assert 0.0 <= val <= 100.0, (
            f"RSI value {val!r} at index {idx} is outside [0, 100] "
            f"(series length={len(prices)})"
        )


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_rsi_bounds_and_warmup_combined(prices: list[float]) -> None:
    """
    **Property 3 (combined): RSI Bounds and Warmup**

    For any closing price series of length N ≥ 14, the computed RSI SHALL
    satisfy both:
      (a) the first 14 values are NaN, and
      (b) all remaining values (where not NaN) are in the range [0, 100].

    **Validates: Requirements 3.4, 3.5**
    """
    df = _build_df(prices)
    result = compute_indicators(df)
    rsi = result["rsi"]

    n = len(prices)

    # (a) First 14 values must be NaN
    warmup_slice = rsi.iloc[:14]
    assert warmup_slice.isna().all(), (
        f"Expected all of the first 14 RSI values to be NaN, "
        f"but got: {warmup_slice.tolist()} (series length={n})"
    )

    # (b) All post-warmup non-NaN values must be in [0, 100]
    post_warmup = rsi.iloc[14:]
    non_nan = post_warmup.dropna()

    if len(non_nan) > 0:
        out_of_bounds = non_nan[(non_nan < 0.0) | (non_nan > 100.0)]
        assert out_of_bounds.empty, (
            f"RSI values out of [0, 100] range found: {out_of_bounds.tolist()} "
            f"(series length={n})"
        )
