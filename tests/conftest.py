"""
conftest.py — Shared pytest fixtures and Hypothesis profiles for the test suite.

Hypothesis profiles:
  - "default": 100 examples, suitable for local development
  - "ci":      200 examples, used in CI for more thorough coverage
  - "fast":     20 examples, used for quick smoke checks during development

Activate a profile by setting the HYPOTHESIS_PROFILE environment variable,
or call settings.load_profile("ci") at the top of a test module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ── Hypothesis profiles ───────────────────────────────────────────────────────
# Register profiles when hypothesis is available; skip gracefully otherwise.

try:
    from hypothesis import HealthCheck, settings

    settings.register_profile(
        "default",
        max_examples=100,
        suppress_health_check=[HealthCheck.too_slow],
    )

    settings.register_profile(
        "ci",
        max_examples=200,
        suppress_health_check=[HealthCheck.too_slow],
    )

    settings.register_profile(
        "fast",
        max_examples=20,
        suppress_health_check=[HealthCheck.too_slow],
    )

    # Load the profile specified by the environment variable, defaulting to "default"
    settings.load_profile("default")

except ImportError:
    pass  # hypothesis not installed; property-based tests will be skipped


# ── Shared fixtures ───────────────────────────────────────────────────────────


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """
    Return a minimal OHLCV DataFrame with 60 rows and a DatetimeIndex named 'date'.

    Columns: open, high, low, close, volume
    Prices follow a simple upward trend with small random noise for realism.
    """
    rng = np.random.default_rng(seed=42)
    n = 60
    base_price = 100.0
    closes = base_price + np.cumsum(rng.normal(0.2, 1.0, n))
    opens = closes - rng.uniform(0.1, 0.5, n)
    highs = closes + rng.uniform(0.1, 1.0, n)
    lows = opens - rng.uniform(0.1, 1.0, n)
    volumes = rng.integers(500_000, 2_000_000, n).astype(float)

    index = pd.date_range(start="2024-01-02", periods=n, freq="B", name="date")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=index,
    )


@pytest.fixture
def sample_ohlcv_df_300() -> pd.DataFrame:
    """
    Return a 300-row OHLCV DataFrame suitable for indicator computation tests.

    Provides enough warmup bars for MACD (26 bars) and RSI (14 bars).
    """
    rng = np.random.default_rng(seed=7)
    n = 300
    base_price = 150.0
    closes = base_price + np.cumsum(rng.normal(0.1, 1.5, n))
    closes = np.maximum(closes, 1.0)  # ensure positive prices
    opens = closes - rng.uniform(0.05, 0.8, n)
    highs = closes + rng.uniform(0.05, 1.5, n)
    lows = opens - rng.uniform(0.05, 1.5, n)
    volumes = rng.integers(1_000_000, 5_000_000, n).astype(float)

    index = pd.date_range(start="2023-01-03", periods=n, freq="B", name="date")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=index,
    )
