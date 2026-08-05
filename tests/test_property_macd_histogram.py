"""
test_property_macd_histogram.py — Property-based test for MACD histogram identity.

Tests Property 2: MACD Histogram Identity.

For any closing price series of length ≥ 26, the computed histogram SHALL equal
``macd_line - signal_line`` for every bar where both values are non-NaN.

**Validates: Requirements 3.1, 3.2, 3.3**
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import compute_indicators

# ── Strategies ────────────────────────────────────────────────────────────────

# Strategy for a single positive finite float representing a closing price.
# Prices must be positive (> 0) and finite to be realistic stock prices.
_positive_price = st.floats(
    min_value=0.01,
    max_value=100_000.0,
    allow_nan=False,
    allow_infinity=False,
)

# Strategy for a price series of length ≥ 26 (minimum for MACD slow EMA span=26).
_price_series_strategy = st.lists(
    _positive_price,
    min_size=26,
    max_size=500,
)


def _build_df(prices: list[float]) -> pd.DataFrame:
    """Build a minimal DataFrame with a ``close`` column and DatetimeIndex named ``date``."""
    n = len(prices)
    index = pd.date_range(start="2020-01-02", periods=n, freq="B", name="date")
    return pd.DataFrame({"close": prices}, index=index)


# ── Property 2: MACD Histogram Identity ──────────────────────────────────────


@given(prices=_price_series_strategy)
@settings(max_examples=100)
def test_macd_histogram_identity(prices: list[float]) -> None:
    """
    **Property 2: MACD Histogram Identity**

    For any closing price series of length ≥ 26, the computed histogram SHALL
    equal ``macd - signal_line`` for every bar where both values are non-NaN.

    Specifically:
      - ``histogram[i] ≈ macd[i] - signal_line[i]`` for all i where both
        ``macd[i]`` and ``signal_line[i]`` are non-NaN.

    **Validates: Requirements 3.1, 3.2, 3.3**
    """
    df = _build_df(prices)
    result = compute_indicators(df)

    macd = result["macd"]
    signal_line = result["signal_line"]
    histogram = result["histogram"]

    # Find bars where both macd and signal_line are non-NaN
    valid_mask = macd.notna() & signal_line.notna()

    # There must be at least one valid bar for a series of length ≥ 26
    assert valid_mask.any(), (
        f"Expected at least one non-NaN bar in a series of length {len(prices)}, "
        f"but found none."
    )

    # For every valid bar, histogram must equal macd - signal_line
    # (within floating-point tolerance)
    expected = macd[valid_mask] - signal_line[valid_mask]
    actual = histogram[valid_mask]

    mismatches = ~np.isclose(actual.values, expected.values, rtol=1e-9, atol=1e-12)
    if mismatches.any():
        bad_indices = np.where(mismatches)[0]
        first_bad = bad_indices[0]
        raise AssertionError(
            f"histogram != macd - signal_line at {mismatches.sum()} bar(s). "
            f"First mismatch at valid-bar index {first_bad}: "
            f"histogram={actual.values[first_bad]}, "
            f"macd - signal_line={expected.values[first_bad]}"
        )
