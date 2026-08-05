"""
test_property_dataframe_normalization.py — Property-based tests for DataFrame normalization.

Tests Property 1: DataFrame Normalization Invariant.

For any DataFrame returned by yfinance (with any column name casing), after
normalization the DataFrame SHALL have all-lowercase column names
(open, high, low, close, volume) and a DatetimeIndex named 'date'.

**Validates: Requirements 1.3**
"""

from __future__ import annotations

import string

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import normalize_dataframe

# ── Required OHLCV column names (canonical lowercase) ─────────────────────────

REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}

# ── Strategies ────────────────────────────────────────────────────────────────

# Strategy for generating a single column name in various casings.
# yfinance may return 'Open', 'OPEN', 'open', 'HIGH', 'Close', etc.
def _casing_variants(name: str) -> st.SearchStrategy[str]:
    """Return a strategy that produces the given name in one of several casings."""
    return st.sampled_from([
        name.lower(),           # 'open'
        name.upper(),           # 'OPEN'
        name.capitalize(),      # 'Open'
        name.title(),           # 'Open' (same as capitalize for single word)
        name.swapcase(),        # 'oPEN' / 'OPEN' depending on input
    ])


# Strategy for a set of 5 column names with independently randomised casing.
_column_names_strategy = st.tuples(
    _casing_variants("open"),
    _casing_variants("high"),
    _casing_variants("low"),
    _casing_variants("close"),
    _casing_variants("volume"),
)

# Strategy for a small positive integer number of rows (1–50).
_num_rows_strategy = st.integers(min_value=1, max_value=50)


def _build_dataframe(
    col_names: tuple[str, str, str, str, str],
    n_rows: int,
) -> pd.DataFrame:
    """Build a synthetic OHLCV DataFrame with the given column names and row count.

    The index is a DatetimeIndex (as yfinance returns), but its name may vary
    to simulate different raw yfinance outputs.
    """
    rng = np.random.default_rng(seed=0)
    closes = 100.0 + np.cumsum(rng.normal(0.1, 1.0, n_rows))
    closes = np.maximum(closes, 1.0)
    opens = closes - rng.uniform(0.05, 0.5, n_rows)
    highs = closes + rng.uniform(0.05, 1.0, n_rows)
    lows = opens - rng.uniform(0.05, 1.0, n_rows)
    volumes = rng.integers(100_000, 2_000_000, n_rows).astype(float)

    open_col, high_col, low_col, close_col, volume_col = col_names

    index = pd.date_range(start="2024-01-02", periods=n_rows, freq="B")
    # Simulate yfinance's default index name ("Date" or "Datetime")
    index.name = "Date"

    return pd.DataFrame(
        {
            open_col: opens,
            high_col: highs,
            low_col: lows,
            close_col: closes,
            volume_col: volumes,
        },
        index=index,
    )


# ── Property 1: Columns are lowercased after normalization ────────────────────


@given(
    col_names=_column_names_strategy,
    n_rows=_num_rows_strategy,
)
@settings(max_examples=100)
def test_normalize_dataframe_columns_are_lowercase(
    col_names: tuple[str, str, str, str, str],
    n_rows: int,
) -> None:
    """
    **Property 1 (columns): DataFrame Normalization Produces Lowercase Column Names**

    For any DataFrame with OHLCV columns in any casing (e.g., 'Open', 'OPEN',
    'open'), after calling normalize_dataframe() all column names SHALL be
    lowercase.

    **Validates: Requirements 1.3**
    """
    df = _build_dataframe(col_names, n_rows)
    result = normalize_dataframe(df)

    for col in result.columns:
        assert col == col.lower(), (
            f"Column {col!r} is not lowercase after normalization. "
            f"Input column names were: {col_names}"
        )


# ── Property 1: Required OHLCV columns are present after normalization ─────────


@given(
    col_names=_column_names_strategy,
    n_rows=_num_rows_strategy,
)
@settings(max_examples=100)
def test_normalize_dataframe_has_required_columns(
    col_names: tuple[str, str, str, str, str],
    n_rows: int,
) -> None:
    """
    **Property 1 (required columns): DataFrame Normalization Preserves OHLCV Columns**

    For any DataFrame with OHLCV columns in any casing, after calling
    normalize_dataframe() the result SHALL contain all of:
    open, high, low, close, volume.

    **Validates: Requirements 1.3**
    """
    df = _build_dataframe(col_names, n_rows)
    result = normalize_dataframe(df)

    missing = REQUIRED_COLUMNS - set(result.columns)
    assert not missing, (
        f"After normalization, required columns are missing: {missing}. "
        f"Input column names were: {col_names}, result columns: {list(result.columns)}"
    )


# ── Property 1: Index is a DatetimeIndex named 'date' after normalization ──────


@given(
    col_names=_column_names_strategy,
    n_rows=_num_rows_strategy,
)
@settings(max_examples=100)
def test_normalize_dataframe_index_is_datetimeindex_named_date(
    col_names: tuple[str, str, str, str, str],
    n_rows: int,
) -> None:
    """
    **Property 1 (index): DataFrame Normalization Produces DatetimeIndex Named 'date'**

    For any DataFrame returned by yfinance (with any column name casing), after
    calling normalize_dataframe() the index SHALL be a DatetimeIndex with
    name == 'date'.

    **Validates: Requirements 1.3**
    """
    df = _build_dataframe(col_names, n_rows)
    result = normalize_dataframe(df)

    assert isinstance(result.index, pd.DatetimeIndex), (
        f"Index is {type(result.index).__name__!r}, expected DatetimeIndex. "
        f"Input column names were: {col_names}"
    )
    assert result.index.name == "date", (
        f"Index name is {result.index.name!r}, expected 'date'. "
        f"Input column names were: {col_names}"
    )


# ── Property 1 (combined): All invariants hold simultaneously ─────────────────


@given(
    col_names=_column_names_strategy,
    n_rows=_num_rows_strategy,
)
@settings(max_examples=100)
def test_normalize_dataframe_all_invariants(
    col_names: tuple[str, str, str, str, str],
    n_rows: int,
) -> None:
    """
    **Property 1 (combined): DataFrame Normalization Invariant**

    For any DataFrame returned by yfinance (with any column name casing), after
    normalize_dataframe() the DataFrame SHALL simultaneously satisfy:
      (a) all column names are lowercase,
      (b) the required OHLCV columns (open, high, low, close, volume) are present,
      (c) the index is a DatetimeIndex named 'date'.

    **Validates: Requirements 1.3**
    """
    df = _build_dataframe(col_names, n_rows)
    result = normalize_dataframe(df)

    # (a) All columns lowercase
    non_lowercase = [c for c in result.columns if c != c.lower()]
    assert not non_lowercase, (
        f"Non-lowercase columns after normalization: {non_lowercase}. "
        f"Input column names were: {col_names}"
    )

    # (b) Required OHLCV columns present
    missing = REQUIRED_COLUMNS - set(result.columns)
    assert not missing, (
        f"Missing required columns after normalization: {missing}. "
        f"Input column names were: {col_names}"
    )

    # (c) DatetimeIndex named 'date'
    assert isinstance(result.index, pd.DatetimeIndex), (
        f"Index type is {type(result.index).__name__!r}, expected DatetimeIndex."
    )
    assert result.index.name == "date", (
        f"Index name is {result.index.name!r}, expected 'date'."
    )


# ── Property 1 (MultiIndex): Flattened MultiIndex columns are also normalized ──


@given(n_rows=_num_rows_strategy)
@settings(max_examples=100)
def test_normalize_dataframe_multiindex_columns_flattened_and_lowercased(
    n_rows: int,
) -> None:
    """
    **Property 1 (MultiIndex): MultiIndex Columns Are Flattened and Lowercased**

    yfinance sometimes returns a MultiIndex column header (e.g., when downloading
    a single ticker with group_by='ticker'). After normalize_dataframe(), the
    result SHALL have flat, lowercase column names and a DatetimeIndex named 'date'.

    **Validates: Requirements 1.3**
    """
    rng = np.random.default_rng(seed=1)
    closes = 100.0 + np.cumsum(rng.normal(0.1, 1.0, n_rows))
    closes = np.maximum(closes, 1.0)
    opens = closes - rng.uniform(0.05, 0.5, n_rows)
    highs = closes + rng.uniform(0.05, 1.0, n_rows)
    lows = opens - rng.uniform(0.05, 1.0, n_rows)
    volumes = rng.integers(100_000, 2_000_000, n_rows).astype(float)

    index = pd.date_range(start="2024-01-02", periods=n_rows, freq="B")
    index.name = "Date"

    # Simulate yfinance MultiIndex: (Price, Ticker) tuples
    multi_cols = pd.MultiIndex.from_tuples([
        ("Open", "AAPL"),
        ("High", "AAPL"),
        ("Low", "AAPL"),
        ("Close", "AAPL"),
        ("Volume", "AAPL"),
    ])
    df = pd.DataFrame(
        np.column_stack([opens, highs, lows, closes, volumes]),
        index=index,
        columns=multi_cols,
    )

    result = normalize_dataframe(df)

    # After normalization, columns must be flat and lowercase
    assert not isinstance(result.columns, pd.MultiIndex), (
        "MultiIndex columns were not flattened by normalize_dataframe()."
    )
    for col in result.columns:
        assert col == col.lower(), (
            f"Column {col!r} is not lowercase after MultiIndex normalization."
        )
    assert isinstance(result.index, pd.DatetimeIndex)
    assert result.index.name == "date"
