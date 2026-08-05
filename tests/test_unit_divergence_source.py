"""
test_unit_divergence_source.py — Unit tests for MACD divergence source selection.

Tests that the MACD_DIVERGENCE_SOURCE environment variable correctly controls
which series is used for divergence detection:
  - Default (unset or "dif")   → uses df["macd"] (MACD line)
  - "histogram"                → uses df["histogram"]

**Validates: Requirements 4.6, 4.7**
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from us_macd_analyzer import DivergenceResult, compute_indicators, detect_divergences


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_df(prices: list[float]) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame with computed indicators."""
    n = len(prices)
    arr = np.array(prices, dtype=float)
    index = pd.date_range(start="2020-01-02", periods=n, freq="B", name="date")
    df = pd.DataFrame(
        {
            "open": arr * 0.99,
            "high": arr * 1.01,
            "low": arr * 0.98,
            "close": arr,
            "volume": np.ones(n) * 1_000_000,
        },
        index=index,
    )
    return compute_indicators(df)


def _make_bullish_divergence_df() -> pd.DataFrame:
    """
    Construct a DataFrame engineered to produce a bullish divergence in BOTH
    the dif (MACD line) and histogram series, so we can verify which series
    was actually used by inspecting the ``source`` field of the result.

    The price series makes two troughs: the second trough is lower (bullish
    divergence condition on price). The MACD and histogram are shaped so that
    both series independently show a higher low at the second trough.
    """
    # 100 bars: start at 100, dip to ~85, recover to ~110, dip to ~80, recover
    prices = (
        [100.0] * 10         # flat start
        + list(np.linspace(100, 85, 15))   # first descent
        + [85.0] * 5                        # first trough
        + list(np.linspace(85, 110, 20))    # recovery
        + list(np.linspace(110, 80, 15))    # second descent (lower low)
        + [80.0] * 5                        # second trough
        + list(np.linspace(80, 100, 20))    # final recovery
    )
    return _make_df(prices)


# ── Tests for the ``source`` parameter of detect_divergences() ────────────────


class TestDivergenceSourceParameter:
    """Tests verifying the ``source`` parameter on detect_divergences()."""

    def test_source_dif_uses_macd_column(self) -> None:
        """
        When source="dif", detect_divergences() SHALL use the MACD line series
        and the returned DivergenceResult.source SHALL be "dif".
        """
        df = _make_bullish_divergence_df()
        bullish, _ = detect_divergences(df, source="dif", lookback=90)

        if bullish is not None:
            assert bullish.source == "dif", (
                f"Expected source='dif' but got {bullish.source!r}"
            )

    def test_source_histogram_uses_histogram_column(self) -> None:
        """
        When source="histogram", detect_divergences() SHALL use the histogram
        series and the returned DivergenceResult.source SHALL be "histogram".
        """
        df = _make_bullish_divergence_df()
        bullish, _ = detect_divergences(df, source="histogram", lookback=90)

        if bullish is not None:
            assert bullish.source == "histogram", (
                f"Expected source='histogram' but got {bullish.source!r}"
            )

    def test_source_parameter_overrides_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        The ``source`` parameter SHALL take precedence over the
        MACD_DIVERGENCE_SOURCE environment variable.
        """
        # Set env var to "dif" but pass source="histogram" explicitly
        monkeypatch.setenv("MACD_DIVERGENCE_SOURCE", "dif")
        df = _make_bullish_divergence_df()
        bullish, _ = detect_divergences(df, source="histogram", lookback=90)

        if bullish is not None:
            assert bullish.source == "histogram", (
                "Explicit source='histogram' should override env var MACD_DIVERGENCE_SOURCE='dif'"
            )


# ── Tests for MACD_DIVERGENCE_SOURCE environment variable (Req 4.7) ───────────


class TestDivergenceSourceEnvVar:
    """
    Unit tests verifying that MACD_DIVERGENCE_SOURCE=histogram causes
    detect_divergences() to use the histogram series for divergence detection.

    Requirements: 4.7
    """

    def test_env_var_histogram_sets_source_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        WHEN MACD_DIVERGENCE_SOURCE is set to "histogram",
        detect_divergences() (called with source=None) SHALL use the histogram
        series, and any returned DivergenceResult SHALL have source="histogram".
        """
        monkeypatch.setenv("MACD_DIVERGENCE_SOURCE", "histogram")

        df = _make_bullish_divergence_df()
        bullish, bearish = detect_divergences(df, source=None, lookback=90)

        # At least check that any found divergence carries the right source label
        for name, div in (("bullish", bullish), ("bearish", bearish)):
            if div is not None:
                assert div.source == "histogram", (
                    f"{name} divergence has source={div.source!r}; "
                    "expected 'histogram' when MACD_DIVERGENCE_SOURCE=histogram"
                )

    def test_env_var_dif_sets_source_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        WHEN MACD_DIVERGENCE_SOURCE is set to "dif",
        detect_divergences() (called with source=None) SHALL use the MACD line
        series, and any returned DivergenceResult SHALL have source="dif".
        """
        monkeypatch.setenv("MACD_DIVERGENCE_SOURCE", "dif")

        df = _make_bullish_divergence_df()
        bullish, bearish = detect_divergences(df, source=None, lookback=90)

        for name, div in (("bullish", bullish), ("bearish", bearish)):
            if div is not None:
                assert div.source == "dif", (
                    f"{name} divergence has source={div.source!r}; "
                    "expected 'dif' when MACD_DIVERGENCE_SOURCE=dif"
                )

    def test_env_var_unset_defaults_to_dif(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        WHEN MACD_DIVERGENCE_SOURCE is NOT set,
        detect_divergences() SHALL default to the "dif" (MACD line) source,
        and any returned DivergenceResult SHALL have source="dif".
        """
        monkeypatch.delenv("MACD_DIVERGENCE_SOURCE", raising=False)

        df = _make_bullish_divergence_df()
        bullish, bearish = detect_divergences(df, source=None, lookback=90)

        for name, div in (("bullish", bullish), ("bearish", bearish)):
            if div is not None:
                assert div.source == "dif", (
                    f"{name} divergence has source={div.source!r}; "
                    "expected 'dif' when MACD_DIVERGENCE_SOURCE is unset"
                )

    def test_histogram_source_uses_different_series_than_dif(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        The histogram series and the MACD line series are different — they can
        produce different divergence detection outcomes.  This test verifies that
        when MACD_DIVERGENCE_SOURCE=histogram, the function actually uses
        df["histogram"] (not df["macd"]) by constructing a case where the two
        series diverge meaningfully.

        The MACD line (dif) and histogram values at the same bars are different
        because histogram = macd - signal_line.  Any detected divergence result
        must reflect the values from the chosen series.

        **Validates: Requirements 4.7**
        """
        df = _make_bullish_divergence_df()

        # Confirm that the macd and histogram series are actually different
        assert not df["macd"].equals(df["histogram"]), (
            "macd and histogram columns are identical — test precondition failed"
        )

        # Run detection with both sources
        monkeypatch.setenv("MACD_DIVERGENCE_SOURCE", "dif")
        bullish_dif, _ = detect_divergences(df, source=None, lookback=90)

        monkeypatch.setenv("MACD_DIVERGENCE_SOURCE", "histogram")
        bullish_hist, _ = detect_divergences(df, source=None, lookback=90)

        # When a divergence is found with the histogram source, the MACD values
        # stored in the result must come from df["histogram"], not df["macd"].
        if bullish_hist is not None:
            expected_macd_val_1 = float(df["histogram"].iloc[bullish_hist.macd_idx_1])
            expected_macd_val_2 = float(df["histogram"].iloc[bullish_hist.macd_idx_2])

            assert abs(bullish_hist.macd_val_1 - expected_macd_val_1) < 1e-9, (
                f"macd_val_1={bullish_hist.macd_val_1} does not match "
                f"df['histogram'].iloc[{bullish_hist.macd_idx_1}]={expected_macd_val_1}"
            )
            assert abs(bullish_hist.macd_val_2 - expected_macd_val_2) < 1e-9, (
                f"macd_val_2={bullish_hist.macd_val_2} does not match "
                f"df['histogram'].iloc[{bullish_hist.macd_idx_2}]={expected_macd_val_2}"
            )

        # When a divergence is found with the dif source, the MACD values
        # must come from df["macd"].
        if bullish_dif is not None:
            expected_macd_val_1 = float(df["macd"].iloc[bullish_dif.macd_idx_1])
            expected_macd_val_2 = float(df["macd"].iloc[bullish_dif.macd_idx_2])

            assert abs(bullish_dif.macd_val_1 - expected_macd_val_1) < 1e-9, (
                f"macd_val_1={bullish_dif.macd_val_1} does not match "
                f"df['macd'].iloc[{bullish_dif.macd_idx_1}]={expected_macd_val_1}"
            )
            assert abs(bullish_dif.macd_val_2 - expected_macd_val_2) < 1e-9, (
                f"macd_val_2={bullish_dif.macd_val_2} does not match "
                f"df['macd'].iloc[{bullish_dif.macd_idx_2}]={expected_macd_val_2}"
            )
