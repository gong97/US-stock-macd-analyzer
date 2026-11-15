"""
us_macd_analyzer.py — Core Analyzer Module

Responsibilities:
  - Fetch OHLCV daily data from Yahoo Finance via yfinance
  - Normalize DataFrames (lowercase columns, DatetimeIndex named 'date')
  - Compute MACD, Signal Line, Histogram, RSI, and SMA indicators
  - Detect bullish and bearish MACD divergences
  - Detect buy and sell signals from divergences
  - Check earnings date proximity warnings
  - Generate two-panel candlestick + MACD charts as PNG files
  - Orchestrate the full per-ticker and multi-ticker analysis pipeline

This module is the US-market counterpart to the A-share analyzer.
Data source: yfinance (replaces AKShare).
All text, labels, and fonts are English/ASCII only — no CJK configuration.
"""

from __future__ import annotations

import os
import re
import logging
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

import pandas as pd

from signal_detector import (
    compute_composite_score,
    danger_label,
    compute_relative_volume,
    skill_1_pullback_to_ma,
    skill_2_low_zone_activity,
    skill_3_high_rv_risk,
    skill_4_high_zone_surge_risk,
    skill_5_low_volume_consolidation,
    skill_6_trend_filter,
)

logger = logging.getLogger(__name__)

# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class DivergenceResult:
    """A detected MACD divergence between two price extrema."""

    kind: Literal["bullish", "bearish"]
    # Bar indices of the two extrema (earlier, later)
    price_idx_1: int
    price_idx_2: int
    macd_idx_1: int
    macd_idx_2: int
    # Price and MACD values at each extremum
    price_val_1: float
    price_val_2: float
    macd_val_1: float
    macd_val_2: float
    source: Literal["dif", "histogram"] = "dif"
    # First bar on which both later extrema are known: a local extremum needs
    # ``window`` bars after it, so this is max(price_idx_2, macd_idx_2) +
    # window. Triggers must not be dated before it. None only for results
    # built by hand; see _confirmation_idx.
    confirm_idx: int | None = None


@dataclass
class BuySignal:
    """Result of buy signal detection for a bullish divergence."""

    ticker: str
    divergence: DivergenceResult
    prerequisites_met: bool
    trigger_type: Literal["ma_cross", "candle_break", "pending", "prereq_failed"]
    trigger_idx: int | None          # Bar index of trigger, None if not fired
    trigger_date: str | None         # ISO date string of trigger bar
    trigger_price: float | None      # Close price at trigger bar
    earnings_warning: bool = False


@dataclass
class SellSignal:
    """A single sell trigger detected after a bearish divergence."""

    ticker: str
    divergence: DivergenceResult
    prerequisites_met: bool
    trigger_type: Literal[
        "break_sma5", "break_sma10", "macd_dead_cross",
        "vol_price_bearish", "upper_shadow", "shrinking_new_high",
        "prereq_failed",
    ]
    trigger_idx: int | None
    trigger_date: str | None
    trigger_price: float | None
    earnings_warning: bool = False


@dataclass
class SkillsResult:
    """Boolean activation state of each of the six trading skills."""

    skill_1: bool   # Pullback to MA
    skill_2: bool   # Low-zone activity
    skill_3: bool   # High RV risk (danger)
    skill_4: bool   # High-zone surge risk (extreme danger)
    skill_5: bool   # Low-volume consolidation
    skill_6: bool   # Trend filter
    relative_volume: float
    composite_score: float
    signal_label: str


@dataclass
class SmtpConfig:
    """SMTP credentials and recipient list for email reporting."""

    host: str
    port: int
    user: str
    password: str
    recipients: list[str]           # Parsed from comma-separated REPORT_EMAIL_TO


@dataclass
class AnalyzeRequest:
    """Parameters for a single analysis run submitted via the web API."""

    codes_text: str
    period: int = 300
    lookback: int = 60
    order: str = "desc"
    fast: int = 12
    slow: int = 26
    signal: int = 9


@dataclass
class TickerResult:
    """Per-ticker result included in the API response."""

    ticker: str
    name: str
    has_bullish_divergence: bool
    has_bearish_divergence: bool
    buy_signal: dict | None
    sell_signals: list[dict]
    skills: dict
    earnings_warning: bool
    chart_url: str | None
    error: str | None = None


# ── Ticker Parsing ────────────────────────────────────────────────────────────

# Accepts 1–5 uppercase ASCII letters, optionally followed by a hyphen and
# 1–2 uppercase letters (e.g., BRK-B, BF-B).
TICKER_PATTERN = re.compile(r"^[A-Z]{1,5}(-[A-Z]{1,2})?$")


def is_valid_ticker(ticker: str) -> bool:
    """Return True if ticker matches the valid US ticker symbol pattern.

    Valid tickers consist of 1–5 uppercase ASCII letters, optionally followed
    by a hyphen and 1–2 uppercase letters (e.g., AAPL, SPY, BRK-B, BF-B).

    Args:
        ticker: The ticker symbol string to validate.

    Returns:
        True if the ticker matches the pattern, False otherwise.
    """
    return bool(TICKER_PATTERN.match(ticker))


def parse_ticker_file(content: str) -> list[tuple[str, str]]:
    """Parse ticker file content, return list of (ticker, name) tuples.

    Handles the following line formats:
      - ``TICKER<TAB>Full Name``  — ticker with associated name
      - ``TICKER``                — ticker only (name defaults to empty string)
      - ``# comment``             — skipped
      - empty lines               — skipped

    Tickers are uppercased and validated against TICKER_PATTERN.
    Duplicate tickers are deduplicated, keeping the first occurrence.

    Args:
        content: Raw text content of the ticker file.

    Returns:
        Ordered list of (ticker, name) tuples for all valid, unique tickers.
    """
    results: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        ticker = parts[0].strip().upper()
        name = parts[1].strip() if len(parts) > 1 else ""
        if not TICKER_PATTERN.match(ticker):
            continue
        if ticker not in seen:
            seen.add(ticker)
            results.append((ticker, name))
    return results


# ── Data fetching ─────────────────────────────────────────────────────────────

# Directory yfinance was last pointed at for its timezone / cookie / ISIN
# caches. yfinance reads no environment variable for this (checked against
# 1.4.1; the old YFINANCE_CACHE_DIR setting here did nothing): the only entry
# point is set_tz_cache_location(), and calling it again with the same
# directory would just close and reopen the cache database.
_YF_CACHE_DIR: str | None = None


def _ensure_yf_cache(cache_dir: str | None) -> None:
    """Point yfinance's on-disk caches at *cache_dir* (default: a temp subdir), once."""
    global _YF_CACHE_DIR
    import tempfile
    import yfinance as yf

    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "yfinance")
    if cache_dir == _YF_CACHE_DIR:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        yf.set_tz_cache_location(cache_dir)
    except Exception as exc:
        # The cache only saves a network round trip per symbol; a download
        # must not fail because the cache directory could not be set.
        logger.debug("fetch_data: could not set the yfinance cache dir: %s", exc)
        return
    _YF_CACHE_DIR = cache_dir


def fetch_data(
    ticker: str,
    period: int = 300,
    cache_dir: str | None = None,
) -> pd.DataFrame | None:
    """Fetch OHLCV daily data from yfinance. Returns None on failure.

    Downloads daily OHLCV data for the given ticker symbol using yfinance.
    The returned DataFrame is normalized to lowercase column names and a
    DatetimeIndex named 'date'.

    Exchange-suffix tickers (e.g., BRK-B) are passed to yfinance unchanged.
    yfinance's on-disk cache (timezones, cookies) is pointed at ``cache_dir``,
    or a ``yfinance`` subdirectory of the system temp directory, so repeated
    downloads do not repeat the timezone lookup.

    Args:
        ticker:    US ticker symbol (e.g., AAPL, SPY, BRK-B).
        period:    Number of trading days of history to fetch (default: 300).
        cache_dir: Optional path to use as the yfinance cache directory.
                   Defaults to ``<system temp>/yfinance``.

    Returns:
        Normalized DataFrame with columns open/high/low/close/volume and a
        DatetimeIndex named 'date', or None if yfinance returns no data or
        raises an exception.
    """
    import yfinance as yf

    _ensure_yf_cache(cache_dir)

    try:
        df = yf.download(
            ticker,
            period=f"{period}d",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        logger.warning("fetch_data: yfinance raised an exception for %s: %s", ticker, exc)
        return None

    if df is None or df.empty:
        logger.warning("fetch_data: yfinance returned no data for %s", ticker)
        return None

    df = normalize_dataframe(df)
    # Yahoo sometimes returns the latest session as a row with no close yet
    # (seen in the 20:30 ET report on 2026-10-19: "close nan" across the
    # report). A NaN last bar also poisons every indicator computed on it,
    # so drop such rows here rather than guarding each consumer.
    if "close" in df.columns:
        dropped = int(df["close"].isna().sum())
        if dropped:
            logger.info("fetch_data: dropped %d row(s) without a close for %s", dropped, ticker)
            df = df[df["close"].notna()]
        if df.empty:
            logger.warning("fetch_data: no rows with a close for %s", ticker)
            return None
    return df


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame to lowercase column names and DatetimeIndex named 'date'.

    Lowercases all column names and ensures the index is a DatetimeIndex
    named 'date'.  Multi-level column headers produced by yfinance (e.g.,
    when downloading a single ticker) are flattened to their first level
    before lowercasing.

    Args:
        df: Raw DataFrame returned by yfinance.

    Returns:
        The same DataFrame (modified in-place) with lowercase column names
        and a DatetimeIndex named 'date'.
    """
    # Flatten MultiIndex columns that yfinance sometimes produces
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df.columns = [str(c).lower() for c in df.columns]

    if df.index.name != "date":
        df.index.name = "date"

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"

    return df


def compute_indicators(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Add macd, signal_line, histogram, rsi, sma5/10/20/60 columns in-place.

    Computes the following indicators and adds them as new columns to df:
      - ``macd``        : EMA(close, fast) - EMA(close, slow), adjust=False
      - ``signal_line`` : EMA(macd, signal), adjust=False
      - ``histogram``   : macd - signal_line
      - ``rsi``         : Wilder-smoothed RSI (alpha=1/rsi_period); first
                          rsi_period bars are set to NaN to avoid look-ahead bias
      - ``sma5``, ``sma10``, ``sma20``, ``sma60``: rolling simple moving averages

    Args:
        df:         DataFrame with a ``close`` column (and a DatetimeIndex).
        fast:       EMA span for the fast MACD line (default: 12).
        slow:       EMA span for the slow MACD line (default: 26).
        signal:     EMA span for the signal line (default: 9).
        rsi_period: Wilder smoothing period for RSI (default: 14).

    Returns:
        The same DataFrame with the new indicator columns added in-place.
    """
    close = df["close"]

    # MACD
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow                          # DIF / MACD_Line
    df["signal_line"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["histogram"] = df["macd"] - df["signal_line"]

    # RSI (Wilder smoothing = EMA with alpha=1/period)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi.iloc[:rsi_period] = float("nan")   # warmup mask
    df["rsi"] = rsi

    # SMAs
    for n in (5, 10, 20, 60):
        df[f"sma{n}"] = close.rolling(n).mean()

    return df


def _find_local_minima(series: pd.Series, window: int = 5) -> list[int]:
    """Return positional indices (0-based) of local minima in *series*.

    A bar at position ``i`` is a local minimum when its value is less than or
    equal to every bar within ``window`` bars on each side.  Bars within
    ``window`` of either end of the series are excluded because the full
    neighbourhood is not available.

    Args:
        series: Numeric pandas Series to scan.
        window: Half-width of the comparison neighbourhood (default: 5).

    Returns:
        Sorted list of 0-based positional indices that are local minima.
    """
    vals = series.values
    n = len(vals)
    result: list[int] = []
    for i in range(window, n - window):
        v = vals[i]
        if all(v <= vals[i - k] for k in range(1, window + 1)) and \
           all(v <= vals[i + k] for k in range(1, window + 1)):
            result.append(i)
    return result


def _find_local_maxima(series: pd.Series, window: int = 5) -> list[int]:
    """Return positional indices (0-based) of local maxima in *series*.

    A bar at position ``i`` is a local maximum when its value is greater than
    or equal to every bar within ``window`` bars on each side.  Bars within
    ``window`` of either end of the series are excluded.

    Args:
        series: Numeric pandas Series to scan.
        window: Half-width of the comparison neighbourhood (default: 5).

    Returns:
        Sorted list of 0-based positional indices that are local maxima.
    """
    vals = series.values
    n = len(vals)
    result: list[int] = []
    for i in range(window, n - window):
        v = vals[i]
        if all(v >= vals[i - k] for k in range(1, window + 1)) and \
           all(v >= vals[i + k] for k in range(1, window + 1)):
            result.append(i)
    return result


def _nearest_extremum(
    extrema_indices: list[int],
    target_idx: int,
    max_distance: int,
) -> int | None:
    """Return the extremum index closest to *target_idx* within *max_distance*.

    When multiple extrema are equidistant, the one with the smaller index is
    returned (i.e., the earlier bar).

    Args:
        extrema_indices: Sorted list of 0-based bar indices of extrema.
        target_idx:      The bar index to search near.
        max_distance:    Maximum allowed distance (inclusive) in bars.

    Returns:
        The closest extremum index, or ``None`` if no extremum is within range.
    """
    candidates = [e for e in extrema_indices if abs(e - target_idx) <= max_distance]
    if not candidates:
        return None
    return min(candidates, key=lambda e: abs(e - target_idx))


def _confirmation_idx(div: DivergenceResult) -> int:
    """Bar from which *div* could have been seen, given data up to that bar."""
    if div.confirm_idx is not None:
        return div.confirm_idx
    # Hand-built result: assume detect_divergences' default extremum window.
    return max(div.price_idx_2, div.macd_idx_2) + 3


def detect_divergences(
    df: pd.DataFrame,
    lookback: int = 60,
    window: int = 3,
    source: str | None = None,
) -> tuple[DivergenceResult | None, DivergenceResult | None]:
    """Detect bullish and bearish MACD divergences in *df*.

    Uses a two-pass algorithm:
      1. Find local price extrema (troughs for bullish, peaks for bearish)
         within the last ``lookback`` bars.
      2. For each price extremum, find the nearest MACD extremum within
         ``window`` bars using nearest-neighbour matching.
      3. Check the divergence condition on consecutive pairs.
      4. Return the most recent qualifying pair (at most one of each kind).

    The MACD series used for divergence detection is controlled by the
    ``source`` parameter (or the ``MACD_DIVERGENCE_SOURCE`` environment
    variable when ``source`` is ``None``):
      - ``"dif"``       → ``df["macd"]`` (the MACD line / DIF line)
      - ``"histogram"`` → ``df["histogram"]``

    Args:
        df:       DataFrame with ``close``, ``macd``, and ``histogram`` columns
                  (produced by :func:`compute_indicators`).
        lookback: Number of most-recent bars to search (default: 60).
        window:   Maximum bar distance for MACD extremum matching (default: 3).
        source:   ``"dif"`` or ``"histogram"``.  When ``None``, the value of
                  the ``MACD_DIVERGENCE_SOURCE`` environment variable is used,
                  defaulting to ``"dif"``.

    Returns:
        A ``(bullish, bearish)`` tuple where each element is either a
        :class:`DivergenceResult` or ``None`` if no divergence was found.
    """
    # ── Resolve source ────────────────────────────────────────────────────────
    if source is None:
        source = os.environ.get("MACD_DIVERGENCE_SOURCE", "dif")

    if source == "histogram":
        macd_series = df["histogram"]
        source_label: Literal["dif", "histogram"] = "histogram"
    else:
        macd_series = df["macd"]
        source_label = "dif"

    price_series = df["close"]

    # ── Restrict to the lookback window ───────────────────────────────────────
    n_total = len(df)
    start_pos = max(0, n_total - lookback)

    price_window = price_series.iloc[start_pos:]
    macd_window = macd_series.iloc[start_pos:]

    # ── Find local extrema (positional indices within the window slice) ───────
    price_troughs = _find_local_minima(price_window, window=window)
    price_peaks = _find_local_maxima(price_window, window=window)
    macd_troughs = _find_local_minima(macd_window, window=window)
    macd_peaks = _find_local_maxima(macd_window, window=window)

    # ── Helper: convert window-slice position to absolute df position ─────────
    def to_abs(pos: int) -> int:
        return start_pos + pos

    # ── Bullish divergence detection ──────────────────────────────────────────
    # Scan consecutive price trough pairs from most recent to oldest.
    # Condition: price[i2] < price[i1]  AND  macd[j2] > macd[j1]
    bullish: DivergenceResult | None = None
    for k in range(len(price_troughs) - 1, 0, -1):
        i2 = price_troughs[k]       # later trough (more recent)
        i1 = price_troughs[k - 1]   # earlier trough

        price_val_2 = price_window.iloc[i2]
        price_val_1 = price_window.iloc[i1]

        # Price must make a lower low
        if price_val_2 >= price_val_1:
            continue

        # Find nearest MACD troughs
        j2 = _nearest_extremum(macd_troughs, i2, window)
        j1 = _nearest_extremum(macd_troughs, i1, window)
        if j1 is None or j2 is None:
            continue

        macd_val_2 = macd_window.iloc[j2]
        macd_val_1 = macd_window.iloc[j1]

        # MACD must make a higher low (bullish divergence)
        if macd_val_2 <= macd_val_1:
            continue

        bullish = DivergenceResult(
            kind="bullish",
            price_idx_1=to_abs(i1),
            price_idx_2=to_abs(i2),
            macd_idx_1=to_abs(j1),
            macd_idx_2=to_abs(j2),
            price_val_1=float(price_val_1),
            price_val_2=float(price_val_2),
            macd_val_1=float(macd_val_1),
            macd_val_2=float(macd_val_2),
            source=source_label,
            confirm_idx=to_abs(max(i2, j2) + window),
        )
        break  # most recent qualifying pair found

    # ── Bearish divergence detection ──────────────────────────────────────────
    # Scan consecutive price peak pairs from most recent to oldest.
    # Condition: price[i2] > price[i1]  AND  macd[j2] < macd[j1]
    bearish: DivergenceResult | None = None
    for k in range(len(price_peaks) - 1, 0, -1):
        i2 = price_peaks[k]       # later peak (more recent)
        i1 = price_peaks[k - 1]   # earlier peak

        price_val_2 = price_window.iloc[i2]
        price_val_1 = price_window.iloc[i1]

        # Price must make a higher high
        if price_val_2 <= price_val_1:
            continue

        # Find nearest MACD peaks
        j2 = _nearest_extremum(macd_peaks, i2, window)
        j1 = _nearest_extremum(macd_peaks, i1, window)
        if j1 is None or j2 is None:
            continue

        macd_val_2 = macd_window.iloc[j2]
        macd_val_1 = macd_window.iloc[j1]

        # MACD must make a lower high (bearish divergence)
        if macd_val_2 >= macd_val_1:
            continue

        bearish = DivergenceResult(
            kind="bearish",
            price_idx_1=to_abs(i1),
            price_idx_2=to_abs(i2),
            macd_idx_1=to_abs(j1),
            macd_idx_2=to_abs(j2),
            price_val_1=float(price_val_1),
            price_val_2=float(price_val_2),
            macd_val_1=float(macd_val_1),
            macd_val_2=float(macd_val_2),
            source=source_label,
            confirm_idx=to_abs(max(i2, j2) + window),
        )
        break  # most recent qualifying pair found

    return bullish, bearish


def detect_buy_signal(
    df: pd.DataFrame,
    bullish: DivergenceResult,
) -> BuySignal:
    """Evaluate bullish-divergence prerequisites and scan for a buy trigger.

    The trigger scan uses a fixed 60-bar forward window from the second price
    trough, matching the analyzer's default divergence lookback, but no
    trigger is dated before the divergence is confirmed: the trough is only
    known ``window`` bars later, and a trigger before that could not have
    been acted on.
    """
    ticker = str(df.attrs.get("ticker", ""))

    def build_signal(
        prerequisites_met: bool,
        trigger_type: Literal["ma_cross", "candle_break", "pending", "prereq_failed"],
        trigger_idx: int | None = None,
    ) -> BuySignal:
        if trigger_idx is None:
            trigger_date = None
            trigger_price = None
        else:
            trigger_date = df.index[trigger_idx].date().isoformat()
            trigger_price = float(df["close"].iloc[trigger_idx])

        return BuySignal(
            ticker=ticker,
            divergence=bullish,
            prerequisites_met=prerequisites_met,
            trigger_type=trigger_type,
            trigger_idx=trigger_idx,
            trigger_date=trigger_date,
            trigger_price=trigger_price,
        )

    required_columns = {"close", "open", "high", "volume", "rsi"}
    if not required_columns.issubset(df.columns):
        return build_signal(False, "prereq_failed")

    trough1 = bullish.price_idx_1
    trough2 = bullish.price_idx_2
    if (
        trough1 < 0
        or trough2 < 0
        or trough1 >= len(df)
        or trough2 >= len(df)
        or trough2 < trough1
    ):
        return build_signal(False, "prereq_failed")

    # Use the price at trough2 (the divergence bar itself) for proximity check,
    # not the latest close. The divergence may have occurred weeks ago and
    # checking the current price against MAs would be meaningless.
    trough2_close = df["close"].iloc[trough2]
    recent_low = df["close"].iloc[max(0, trough2 - 20):trough2 + 1].min()

    proximity_checks: list[bool] = []
    for sma_col in ("sma60", "sma120"):
        if sma_col in df.columns:
            sma_value = df[sma_col].iloc[trough2]
            if pd.notna(sma_value) and sma_value > 0:
                proximity_checks.append(abs(trough2_close - sma_value) / sma_value <= 0.10)

    if pd.notna(recent_low) and recent_low > 0:
        proximity_checks.append((trough2_close - recent_low) / recent_low <= 0.05)

    price_proximity_ok = any(proximity_checks)

    rsi1 = df["rsi"].iloc[trough1]
    rsi2 = df["rsi"].iloc[trough2]
    rsi_ok = pd.notna(rsi1) and pd.notna(rsi2) and rsi2 >= rsi1

    volume2 = df["volume"].iloc[trough2]
    # The 30 bars up to the trough, not the last 30 of the frame: the latter
    # moves with every new bar, so the verdict on an old trough kept changing.
    avg_volume_30 = df["volume"].iloc[max(0, trough2 - 29):trough2 + 1].mean()
    volume_ok = (
        pd.notna(volume2)
        and pd.notna(avg_volume_30)
        and avg_volume_30 > 0
        and volume2 >= 0.5 * avg_volume_30
    )

    if not (price_proximity_ok and rsi_ok and volume_ok):
        return build_signal(False, "prereq_failed")

    # One pass in time order, earliest trigger wins; ma_cross only takes
    # precedence when both fire on the same bar. Searching all bars for
    # ma_cross before looking at candle_break (as this did until 2026-10-06)
    # let a later ma_cross replace a candle_break the report had already
    # shown -- a buy taken back after the fact.
    #
    # The first bullish candle may precede confirmation (its high is known
    # when it closes); only the break above that high has to come after.
    confirm = _confirmation_idx(bullish)
    scan_end = min(trough2 + 60, len(df))
    has_smas = "sma5" in df.columns and "sma10" in df.columns
    first_bullish_high: float | None = None
    for idx in range(trough2 + 1, scan_end):
        close = df["close"].iloc[idx]
        if idx >= confirm and pd.notna(close):
            if has_smas:
                sma5 = df["sma5"].iloc[idx]
                sma10 = df["sma10"].iloc[idx]
                if pd.notna(sma5) and pd.notna(sma10) and close > sma5 and close > sma10:
                    return build_signal(True, "ma_cross", idx)
            if first_bullish_high is not None and close > first_bullish_high:
                return build_signal(True, "candle_break", idx)

        # Recorded after the checks, so the break must come on a later bar.
        if first_bullish_high is None:
            open_price = df["open"].iloc[idx]
            high = df["high"].iloc[idx]
            if pd.notna(close) and pd.notna(open_price) and close > open_price and pd.notna(high):
                first_bullish_high = float(high)

    return build_signal(True, "pending")


def detect_sell_signal(
    df: pd.DataFrame,
    bearish: DivergenceResult,
) -> list[SellSignal]:
    """Evaluate bearish-divergence prerequisites and collect sell triggers."""
    ticker = str(df.attrs.get("ticker", ""))

    def build_signal(
        prerequisites_met: bool,
        trigger_type: Literal[
            "break_sma5", "break_sma10", "macd_dead_cross",
            "vol_price_bearish", "upper_shadow", "shrinking_new_high",
            "prereq_failed",
        ],
        trigger_idx: int | None = None,
    ) -> SellSignal:
        if trigger_idx is None:
            trigger_date = None
            trigger_price = None
        else:
            trigger_date = df.index[trigger_idx].date().isoformat()
            trigger_price = float(df["close"].iloc[trigger_idx])

        return SellSignal(
            ticker=ticker,
            divergence=bearish,
            prerequisites_met=prerequisites_met,
            trigger_type=trigger_type,
            trigger_idx=trigger_idx,
            trigger_date=trigger_date,
            trigger_price=trigger_price,
        )

    required_columns = {"open", "high", "close", "volume", "rsi"}
    if not required_columns.issubset(df.columns):
        return [build_signal(False, "prereq_failed")]

    peak_idx = bearish.price_idx_2
    if peak_idx < 0 or peak_idx >= len(df):
        return [build_signal(False, "prereq_failed")]

    peak_rsi = df["rsi"].iloc[peak_idx]
    # RSI must be overbought at peak (≥65) AND show a meaningful decline:
    # at least 2 of the next 5 bars must be below the peak RSI, not just any one.
    decline_window = df["rsi"].iloc[peak_idx + 1:min(peak_idx + 6, len(df))]
    declines = [
        peak_idx + 1 + k
        for k, value in enumerate(decline_window)
        if pd.notna(peak_rsi) and value < peak_rsi
    ]
    rsi_ok = pd.notna(peak_rsi) and peak_rsi >= 65 and len(declines) >= 2
    if not rsi_ok:
        return [build_signal(False, "prereq_failed")]

    # Nothing fires before the peak is confirmed, nor before the bar on which
    # the second RSI decline closes -- until then the prerequisite is unknown.
    rsi_known_idx = declines[1]
    scan_start = max(_confirmation_idx(bearish), rsi_known_idx)

    signals: list[SellSignal] = []
    fired: set[str] = set()
    scan_end = min(peak_idx + 60, len(df))

    def add_once(
        trigger_type: Literal[
            "break_sma5", "break_sma10", "macd_dead_cross",
            "vol_price_bearish", "upper_shadow", "shrinking_new_high",
        ],
        idx: int,
    ) -> None:
        if trigger_type not in fired:
            fired.add(trigger_type)
            signals.append(build_signal(True, trigger_type, idx))

    for idx in range(scan_start, scan_end):
        close = df["close"].iloc[idx]
        prev_close = df["close"].iloc[idx - 1]

        if "sma5" in df.columns:
            sma5 = df["sma5"].iloc[idx]
            prev_sma5 = df["sma5"].iloc[idx - 1]
            if (
                pd.notna(prev_close)
                and pd.notna(prev_sma5)
                and pd.notna(close)
                and pd.notna(sma5)
                and prev_close >= prev_sma5
                and close < sma5
            ):
                add_once("break_sma5", idx)

        if "sma10" in df.columns:
            sma10 = df["sma10"].iloc[idx]
            prev_sma10 = df["sma10"].iloc[idx - 1]
            if (
                pd.notna(prev_close)
                and pd.notna(prev_sma10)
                and pd.notna(close)
                and pd.notna(sma10)
                and prev_close >= prev_sma10
                and close < sma10
            ):
                add_once("break_sma10", idx)

        if "macd" in df.columns and "signal_line" in df.columns:
            macd = df["macd"].iloc[idx]
            signal_line = df["signal_line"].iloc[idx]
            prev_macd = df["macd"].iloc[idx - 1]
            prev_signal_line = df["signal_line"].iloc[idx - 1]
            if (
                pd.notna(prev_macd)
                and pd.notna(prev_signal_line)
                and pd.notna(macd)
                and pd.notna(signal_line)
                and prev_macd >= prev_signal_line
                and macd < signal_line
            ):
                add_once("macd_dead_cross", idx)

        volume = df["volume"].iloc[idx]
        avg_volume_20 = df["volume"].iloc[max(0, idx - 19):idx + 1].mean()
        price_stall = (
            pd.notna(close)
            and pd.notna(prev_close)
            and prev_close > 0
            and (close <= prev_close or abs(close - prev_close) / prev_close <= 0.01)
        )
        if (
            pd.notna(volume)
            and pd.notna(avg_volume_20)
            and avg_volume_20 > 0
            and volume >= 1.3 * avg_volume_20
            and price_stall
        ):
            add_once("vol_price_bearish", idx)

        open_price = df["open"].iloc[idx]
        high = df["high"].iloc[idx]
        candle_body = abs(close - open_price) if pd.notna(close) and pd.notna(open_price) else float("nan")
        upper_shadow = high - max(open_price, close) if pd.notna(high) and pd.notna(candle_body) else float("nan")
        # Both conditions must hold: upper shadow is large relative to the body
        # AND significant in absolute price terms. Using OR caused near-daily false
        # positives on any ticker with intraday volatility > 2%.
        if (
            pd.notna(upper_shadow)
            and pd.notna(candle_body)
            and pd.notna(close)
            and close > 0
            and candle_body > 0
            and upper_shadow >= 1.5 * candle_body
            and upper_shadow >= 0.02 * close
        ):
            add_once("upper_shadow", idx)

    peak_high = df["high"].iloc[peak_idx]
    peak_volume = df["volume"].iloc[peak_idx]
    if pd.notna(peak_high) and pd.notna(peak_volume) and peak_volume > 0:
        for idx in range(scan_start, scan_end):
            high = df["high"].iloc[idx]
            avg_volume_since_peak = df["volume"].iloc[peak_idx + 1:idx + 1].mean()
            if (
                pd.notna(high)
                and high > peak_high
                and pd.notna(avg_volume_since_peak)
                and avg_volume_since_peak <= 0.7 * peak_volume
            ):
                add_once("shrinking_new_high", idx)
                break

    return sorted(
        signals,
        key=lambda signal: signal.trigger_idx if signal.trigger_idx is not None else len(df),
    )


def check_earnings_warning(
    ticker: str,
    analysis_date: date,
    window_days: int = 7,
) -> bool:
    """Return True if the next earnings date is close to analysis_date."""
    import yfinance as yf

    env_window_days = os.environ.get("EARNINGS_WINDOW_DAYS")
    if env_window_days:
        try:
            window_days = int(env_window_days)
        except ValueError:
            logger.debug("Invalid EARNINGS_WINDOW_DAYS value: %s", env_window_days)

    def coerce_date(value: object) -> date | None:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if hasattr(value, "date"):
            try:
                return value.date()
            except TypeError:
                return None
        if isinstance(value, date):
            return date(value.year, value.month, value.day)

        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed.date()

    def extract_earnings_date(calendar: object) -> date | None:
        if calendar is None:
            return None

        if isinstance(calendar, pd.DataFrame):
            if calendar.empty and len(calendar.columns) == 0:
                return None
            if len(calendar.columns) > 0:
                column_date = coerce_date(calendar.columns[0])
                if column_date is not None:
                    return column_date
            for key in ("Earnings Date", "EarningsDate"):
                if key in calendar.index:
                    row = calendar.loc[key]
                    if isinstance(row, pd.Series):
                        for value in row:
                            earnings_date = coerce_date(value)
                            if earnings_date is not None:
                                return earnings_date
                    else:
                        return coerce_date(row)
            for value in calendar.to_numpy().ravel():
                earnings_date = coerce_date(value)
                if earnings_date is not None:
                    return earnings_date
            return None

        if isinstance(calendar, pd.Series):
            for key in ("Earnings Date", "EarningsDate"):
                if key in calendar.index:
                    return coerce_date(calendar.loc[key])
            for value in calendar:
                earnings_date = coerce_date(value)
                if earnings_date is not None:
                    return earnings_date
            return None

        if isinstance(calendar, dict):
            for key in ("Earnings Date", "EarningsDate"):
                if key in calendar:
                    value = calendar[key]
                    if isinstance(value, (list, tuple)) and value:
                        value = value[0]
                    return coerce_date(value)
            for value in calendar.values():
                if isinstance(value, (list, tuple)) and value:
                    value = value[0]
                earnings_date = coerce_date(value)
                if earnings_date is not None:
                    return earnings_date
            return None

        return coerce_date(calendar)

    # ETFs and funds have no earnings calendar, so Yahoo answers the
    # fundamentals endpoint with a 404. That is an expected outcome here, not a
    # failure, but yfinance prints it through its own logger before returning.
    # Muting that logger for the duration keeps a normal run's output clean --
    # six 404s per run otherwise look like something is broken.
    yf_logger = logging.getLogger("yfinance")
    previous_level = yf_logger.level
    yf_logger.setLevel(logging.CRITICAL)
    try:
        calendar = yf.Ticker(ticker).calendar
        earnings_date = extract_earnings_date(calendar)
        if earnings_date is None:
            return False
        delta_days = abs((earnings_date - analysis_date).days)
        return delta_days <= window_days
    except Exception as exc:
        logger.debug("Failed to fetch earnings calendar for %s: %s", ticker, exc)
        return False
    finally:
        yf_logger.setLevel(previous_level)


def generate_chart(
    df: pd.DataFrame,
    ticker: str,
    bullish: DivergenceResult | None,
    bearish: DivergenceResult | None,
    buy_signal: BuySignal | None,
    sell_signals: list[SellSignal],
    output_path: str,
) -> None:
    """Save two-panel candlestick + MACD chart as PNG."""
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        os.makedirs("/tmp/matplotlib", exist_ok=True)
    except OSError:
        # Fallback on Windows or environments where /tmp is unavailable.
        os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
        os.makedirs(os.path.join(tempfile.gettempdir(), "matplotlib"), exist_ok=True)

    import matplotlib
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    # No pyplot here. pyplot keeps one process-wide "current figure", and
    # ThreadingHTTPServer runs this from several request threads at once:
    # plt.savefig() then saves whichever thread's figure happens to be
    # current. A Figure built directly belongs to this call alone, and the
    # Agg canvas it saves through needs no backend switch.
    matplotlib.rcParams["font.family"] = ["DejaVu Sans"]

    if not os.path.dirname(output_path):
        output_dir = os.getcwd()
    else:
        output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    dates = pd.to_datetime(df.index)
    date_nums = mdates.date2num(dates.to_pydatetime())
    width = 0.6

    fig = Figure(figsize=(12, 7))
    ax_price, ax_macd = fig.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax_price.set_title(f"{ticker} Technical Chart")
    ax_price.set_ylabel("Price")
    ax_macd.set_ylabel("MACD")
    ax_macd.set_xlabel("Date")

    # Candlesticks
    for x, open_price, high, low, close_price in zip(
        date_nums,
        df["open"],
        df["high"],
        df["low"],
        df["close"],
    ):
        if pd.isna(open_price) or pd.isna(high) or pd.isna(low) or pd.isna(close_price):
            continue
        color = "green" if close_price >= open_price else "red"
        ax_price.add_line(Line2D([x, x], [low, high], color=color, linewidth=1))
        rect = Rectangle(
            (x - width / 2, min(open_price, close_price)),
            width,
            abs(close_price - open_price) if abs(close_price - open_price) > 0 else 0.01,
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
            alpha=0.8,
            zorder=2,
        )
        ax_price.add_patch(rect)

    # Overlay SMAs
    sma_colors = {
        "sma5": "blue",
        "sma10": "orange",
        "sma20": "magenta",
        "sma60": "cyan",
    }
    for sma_col, color in sma_colors.items():
        if sma_col in df.columns:
            ax_price.plot(dates, df[sma_col], label=sma_col.upper(), color=color, linewidth=1.2)

    # Divergence annotation helper
    def plot_divergence(div: DivergenceResult | None, price_ax, macd_ax, marker_color: str, label: str) -> None:
        if div is None:
            return
        if div.price_idx_1 < 0 or div.price_idx_2 >= len(df):
            return
        x1 = date_nums[div.price_idx_1]
        x2 = date_nums[div.price_idx_2]
        y1 = df["close"].iloc[div.price_idx_1]
        y2 = df["close"].iloc[div.price_idx_2]
        price_ax.plot([x1, x2], [y1, y2], color=marker_color, linestyle="--", linewidth=1.5, zorder=4)

        macd_series = df[div.source] if div.source in df.columns else df["macd"]
        m1 = macd_series.iloc[div.macd_idx_1]
        m2 = macd_series.iloc[div.macd_idx_2]
        if pd.notna(m1) and pd.notna(m2):
            macd_ax.plot([x1, x2], [m1, m2], color=marker_color, linestyle="--", linewidth=1.5, zorder=3)
        price_ax.text(
            x2,
            y2,
            label,
            color=marker_color,
            fontsize=8,
            verticalalignment="bottom",
            horizontalalignment="right",
            zorder=5,
        )

    plot_divergence(bullish, ax_price, ax_macd, "green", "Bullish Div")
    plot_divergence(bearish, ax_price, ax_macd, "red", "Bearish Div")

    # Buy / sell markers
    if buy_signal is not None and buy_signal.trigger_idx is not None:
        idx = buy_signal.trigger_idx
        if 0 <= idx < len(df):
            ax_price.scatter(
                date_nums[idx],
                df["close"].iloc[idx],
                marker="^",
                color="green",
                s=70,
                zorder=10,
                label="Buy Signal",
            )

    for sell in sell_signals or []:
        if sell.trigger_idx is None:
            continue
        idx = sell.trigger_idx
        if 0 <= idx < len(df):
            ax_price.scatter(
                date_nums[idx],
                df["close"].iloc[idx],
                marker="v",
                color="red",
                s=70,
                zorder=10,
                label="Sell Signal",
            )

    # MACD panel
    if "macd" in df.columns:
        ax_macd.plot(dates, df["macd"], label="MACD", color="black", linewidth=1)
    if "signal_line" in df.columns:
        ax_macd.plot(dates, df["signal_line"], label="Signal Line", color="orange", linewidth=1)
    if "histogram" in df.columns:
        histogram = df["histogram"].fillna(0)
        colors = ["green" if value >= 0 else "red" for value in histogram]
        ax_macd.bar(dates, histogram, width=width, color=colors, alpha=0.6, align="center", zorder=1)

    ax_price.legend(fontsize=8, loc="upper left")
    ax_macd.legend(fontsize=8, loc="upper left")
    ax_price.grid(True, linestyle=":", alpha=0.4)
    ax_macd.grid(True, linestyle=":", alpha=0.4)
    ax_price.set_xlim(date_nums[0] - width, date_nums[-1] + width)
    ax_macd.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_macd.xaxis.set_major_formatter(mdates.AutoDateFormatter(mdates.AutoDateLocator()))
    fig.autofmt_xdate(rotation=25)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def analyze_ticker(
    ticker: str,
    name: str = "",
    period: int = 300,
    lookback: int = 60,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
    output_dir: str = "web_runs/default",
) -> dict:
    """Full pipeline for one ticker. Returns result dict."""
    os.makedirs(output_dir, exist_ok=True)

    result = {
        "ticker": ticker,
        "name": name,
        "has_bullish_divergence": False,
        "has_bearish_divergence": False,
        "buy_signal": None,
        "sell_signals": [],
        "skills": {},
        "earnings_warning": False,
        "chart_url": None,
        "error": None,
    }

    df = fetch_data(ticker, period=period)
    if df is None:
        result["error"] = f"Failed to fetch data for {ticker}"
        return result

    df.attrs["ticker"] = ticker
    compute_indicators(df, fast=fast, slow=slow, signal=signal_period)
    bullish, bearish = detect_divergences(df, lookback=lookback)

    buy_signal = detect_buy_signal(df, bullish) if bullish is not None else None
    sell_signals = detect_sell_signal(df, bearish) if bearish is not None else []
    earnings_warning = check_earnings_warning(ticker, date.today())

    # The score is retired from the report (see signal_detector) and no longer
    # gates the ML rank; it stays in skills for research. Its buy labels are not
    # carried at all.
    composite_score, _ = compute_composite_score(df, has_macd_divergence=bullish is not None)
    rv_series = compute_relative_volume(df["volume"]) if "volume" in df.columns else pd.Series(dtype=float)
    relative_volume = float(rv_series.iloc[-1]) if len(rv_series) > 0 and pd.notna(rv_series.iloc[-1]) else None
    skill_3 = bool(skill_3_high_rv_risk(df))
    skill_4 = bool(skill_4_high_zone_surge_risk(df))
    result["skills"] = {
        "skill_1": bool(skill_1_pullback_to_ma(df)),
        "skill_2": bool(skill_2_low_zone_activity(df)),
        "skill_3": skill_3,
        "skill_4": skill_4,
        "skill_5": bool(skill_5_low_volume_consolidation(df)),
        "skill_6": bool(skill_6_trend_filter(df)),
        "relative_volume": relative_volume,
        "composite_score": composite_score,
        "danger": danger_label(skill_3, skill_4),
    }

    chart_path = os.path.join(output_dir, f"{ticker}.png")
    try:
        generate_chart(df, ticker, bullish, bearish, buy_signal, sell_signals, chart_path)
        result["chart_url"] = chart_path
    except Exception as exc:
        logger.warning("analyze_ticker: failed to generate chart for %s: %s", ticker, exc)
        result["error"] = result["error"] or f"Chart generation failed for {ticker}: {exc}"

    result["has_bullish_divergence"] = bullish is not None
    result["has_bearish_divergence"] = bearish is not None
    # Dates of the two price extremes each divergence is drawn between.
    result["divergence_spans"] = {
        kind: [df.index[div.price_idx_1].date().isoformat(), df.index[div.price_idx_2].date().isoformat()]
        for kind, div in (("bullish", bullish), ("bearish", bearish))
        if div is not None
    }
    result["buy_signal"] = asdict(buy_signal) if buy_signal is not None else None
    result["sell_signals"] = [asdict(signal) for signal in sell_signals]
    result["earnings_warning"] = earnings_warning

    return result


def run_analysis(
    tickers: list[tuple[str, str]],
    output_dir: str,
    period: int = 300,
    lookback: int = 60,
    order: str = "desc",
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> list[dict]:
    """Run analysis for all tickers, returned in watchlist order.

    ``order`` is accepted and ignored. It used to sort by the six-skill
    composite score, which tested as having no edge on US large caps
    (scripts/skill_eval.py) and is no longer a ranking. Watchlist order is the
    user's own, and carries no claim the data does not support.
    """
    os.makedirs(output_dir, exist_ok=True)
    results: list[dict] = []

    for ticker, name in tickers:
        try:
            result = analyze_ticker(
                ticker,
                name=name,
                period=period,
                lookback=lookback,
                fast=fast,
                slow=slow,
                signal_period=signal_period,
                output_dir=output_dir,
            )
        except Exception as exc:
            logger.warning("run_analysis: exception during analysis of %s: %s", ticker, exc)
            result = {
                "ticker": ticker,
                "name": name,
                "has_bullish_divergence": False,
                "has_bearish_divergence": False,
                "buy_signal": None,
                "sell_signals": [],
                "skills": {},
                "earnings_warning": False,
                "chart_url": None,
                "error": str(exc),
            }
        results.append(result)

    return results
