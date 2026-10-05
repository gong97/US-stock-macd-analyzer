"""
test_property_sell_signal_ordering.py - Property-based tests for sell signals.

Tests Property 9: Sell Signal Ordering.

For any bearish divergence scenario that produces multiple sell signals,
detect_sell_signal() SHALL return signals sorted by trigger_idx ascending.

Validates: Requirements 6.6
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from us_macd_analyzer import DivergenceResult, detect_sell_signal


TRIGGER_TYPES = [
    "break_sma5",
    "break_sma10",
    "macd_dead_cross",
    "vol_price_bearish",
    "upper_shadow",
    "shrinking_new_high",
]


def _base_sell_signal_df() -> pd.DataFrame:
    """Build a deterministic DataFrame where the RSI prerequisite passes."""
    n = 90
    index = pd.date_range(start="2024-01-02", periods=n, freq="B", name="date")
    df = pd.DataFrame(
        {
            "open": np.full(n, 99.0),
            "high": np.full(n, 101.0),
            "low": np.full(n, 98.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 1_000.0),
            "rsi": np.full(n, 50.0),
            "sma5": np.full(n, 99.0),
            "sma10": np.full(n, 97.0),
            "macd": np.full(n, 0.5),
            "signal_line": np.full(n, 0.0),
        },
        index=index,
    )
    df.attrs["ticker"] = "TEST"

    peak_idx = 30
    df.loc[df.index[peak_idx], "rsi"] = 70.0
    df.loc[df.index[peak_idx + 1], "rsi"] = 60.0
    df.loc[df.index[peak_idx], "high"] = 110.0
    df.loc[df.index[peak_idx], "volume"] = 2_000.0
    return df


def _bearish_divergence() -> DivergenceResult:
    """Return a valid bearish divergence with the recent peak at bar 30."""
    return DivergenceResult(
        kind="bearish",
        price_idx_1=20,
        price_idx_2=30,
        macd_idx_1=20,
        macd_idx_2=30,
        price_val_1=105.0,
        price_val_2=110.0,
        macd_val_1=2.0,
        macd_val_2=1.0,
    )


def _activate_trigger(df: pd.DataFrame, trigger_type: str) -> None:
    """Mutate df to activate one sell trigger at a fixed post-peak bar.

    Bars start at 34: the peak at 30 is confirmed at 33 (three bars after),
    and detect_sell_signal fires nothing before confirmation.
    """
    if trigger_type == "macd_dead_cross":
        idx = 34
        df.loc[df.index[idx - 1], ["macd", "signal_line"]] = [0.5, 0.0]
        df.loc[df.index[idx], ["macd", "signal_line"]] = [-0.1, 0.0]
    elif trigger_type == "break_sma5":
        idx = 35
        df.loc[df.index[idx - 1], ["close", "sma5"]] = [101.0, 99.0]
        df.loc[df.index[idx], ["close", "sma5"]] = [98.0, 99.0]
    elif trigger_type == "break_sma10":
        idx = 36
        df.loc[df.index[idx - 1], ["close", "sma10"]] = [101.0, 97.0]
        df.loc[df.index[idx], ["close", "sma10"]] = [96.0, 97.0]
    elif trigger_type == "upper_shadow":
        idx = 37
        df.loc[df.index[idx], ["open", "close", "high"]] = [100.0, 101.0, 104.0]
    elif trigger_type == "vol_price_bearish":
        idx = 38
        df.loc[df.index[idx - 1], "close"] = 100.0
        df.loc[df.index[idx], ["close", "volume"]] = [100.5, 2_000.0]
    elif trigger_type == "shrinking_new_high":
        idx = 39
        df.loc[df.index[31:idx + 1], "volume"] = 1_000.0
        df.loc[df.index[idx], "high"] = 111.0


@given(
    trigger_types=st.lists(
        st.sampled_from(TRIGGER_TYPES),
        min_size=2,
        max_size=len(TRIGGER_TYPES),
        unique=True,
    ),
)
@settings(max_examples=100)
def test_sell_signals_are_sorted_by_trigger_idx(trigger_types: list[str]) -> None:
    """
    Property 9: Sell Signal Ordering.

    For any generated scenario that produces multiple sell signals, the result
    must be sorted by trigger_idx in ascending order.
    """
    df = _base_sell_signal_df()
    bearish = _bearish_divergence()
    for trigger_type in trigger_types:
        _activate_trigger(df, trigger_type)

    signals = detect_sell_signal(df, bearish)
    triggered_indices = [
        signal.trigger_idx for signal in signals if signal.trigger_idx is not None
    ]

    assume(len(triggered_indices) >= 2)
    assert triggered_indices == sorted(triggered_indices)

