"""
test_property_buy_signal_prerequisites.py - Property-based tests for buy signals.

Tests Property 8: Buy Signal Prerequisite Completeness.

For any bullish divergence scenario where at least one prerequisite condition
fails, detect_buy_signal() SHALL return a prereq_failed signal.

Validates: Requirements 5.1, 5.2
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import DivergenceResult, detect_buy_signal


def _base_buy_signal_df() -> pd.DataFrame:
    """Build a deterministic DataFrame where all buy prerequisites pass."""
    n = 90
    index = pd.date_range(start="2024-01-02", periods=n, freq="B", name="date")
    close = np.full(n, 100.0)
    open_price = np.full(n, 99.0)
    high = np.full(n, 101.0)
    volume = np.full(n, 1_000.0)
    rsi = np.full(n, 50.0)

    df = pd.DataFrame(
        {
            "open": open_price,
            "high": high,
            "low": np.full(n, 98.0),
            "close": close,
            "volume": volume,
            "rsi": rsi,
            "sma5": np.full(n, 99.0),
            "sma10": np.full(n, 99.0),
            "sma60": np.full(n, 100.0),
            "sma120": np.full(n, 100.0),
        },
        index=index,
    )
    df.attrs["ticker"] = "TEST"
    return df


def _bullish_divergence() -> DivergenceResult:
    """Return a valid bullish divergence with two troughs inside the frame."""
    return DivergenceResult(
        kind="bullish",
        price_idx_1=30,
        price_idx_2=60,
        macd_idx_1=30,
        macd_idx_2=60,
        price_val_1=100.0,
        price_val_2=95.0,
        macd_val_1=-2.0,
        macd_val_2=-1.0,
    )


@given(
    failed_prerequisite=st.sampled_from(["price_proximity", "rsi", "volume"]),
)
@settings(max_examples=100)
def test_buy_signal_prerequisite_failure_returns_prereq_failed(
    failed_prerequisite: str,
) -> None:
    """
    Property 8: Buy Signal Prerequisite Completeness.

    For any bullish divergence scenario where at least one prerequisite
    condition fails, the result must be a prereq_failed signal.
    """
    df = _base_buy_signal_df()
    bullish = _bullish_divergence()

    if failed_prerequisite == "price_proximity":
        # Proximity is evaluated at the divergence bar (price_idx_2), not the
        # latest bar -- detect_buy_signal does this deliberately, since a
        # divergence from weeks ago says nothing about today's price. Mutating
        # the final bar therefore leaves the prerequisite passing.
        trough2 = bullish.price_idx_2
        df.loc[df.index[trough2], "close"] = 120.0
        df.loc[df.index[trough2], ["sma60", "sma120"]] = 100.0
        # Also lift the preceding window so the "within 5% of recent low"
        # fallback cannot rescue the check.
        df.loc[df.index[max(0, trough2 - 20):trough2], "close"] = 100.0
    elif failed_prerequisite == "rsi":
        df.loc[df.index[bullish.price_idx_1], "rsi"] = 55.0
        df.loc[df.index[bullish.price_idx_2], "rsi"] = 40.0
    else:
        df.loc[df.index[bullish.price_idx_2], "volume"] = 100.0

    result = detect_buy_signal(df, bullish)

    assert result.prerequisites_met is False
    assert result.trigger_type == "prereq_failed"
    assert result.trigger_idx is None
    assert result.trigger_date is None
    assert result.trigger_price is None

