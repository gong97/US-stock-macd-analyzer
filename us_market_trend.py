"""Broad-market index MACD trend analysis (daily + weekly).

Runs the same MACD divergence machinery used for individual tickers against a
handful of broad-market ETFs, producing a "market trend" verdict intended to sit
at the top of the daily email report.

Reuses the existing pipeline rather than reimplementing indicators:
  - ``fetch_data``          daily OHLCV via yfinance
  - ``compute_indicators``  MACD(12,26,9) + RSI + SMAs
  - ``detect_divergences``  bullish/bearish divergence detection

Weekly bars are derived from daily bars via ``resample('W-FRI')``, so the daily
and weekly views always come from a single download per index.

Note on the choice of proxies: the US market has no direct equivalent of the
A-share index feeds, so liquid ETFs stand in for the indices themselves. They
track their benchmarks closely enough for MACD state, and yfinance serves them
through the same path as any other ticker — no separate index API to maintain.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from us_macd_analyzer import compute_indicators, detect_divergences, fetch_data

logger = logging.getLogger(__name__)

# Broad-market proxies shown in the email report.
DEFAULT_INDEXES: list[tuple[str, str]] = [
    ("SPY", "S&P 500"),
    ("QQQ", "Nasdaq-100"),
    ("DIA", "Dow Jones"),
    ("IWM", "Russell 2000"),
]

# Per-timeframe weight when combining into a single verdict.
# Weekly represents the intermediate-term trend and outranks daily.
_WEEKLY_WEIGHT = 2.0
_DAILY_WEIGHT = 1.0

# Minimum bars required before a timeframe is scored at all. Below this the
# MACD warmup dominates and the reading is noise.
_MIN_BARS_MARGIN = 5

# Weekly MACD needs the 52-week lookback plus ~52 weeks of warmup for the
# 26-week EMA to forget its seed ((25/27)^n: 13% after 26 bars, 2% after 52).
# Shared with us_macd_weekly so the stock and index views use one rule.
MIN_WEEKLY_MACD_BARS = 104
# Daily bars fetched when a weekly MACD is needed: ~160 weekly bars.
WEEKLY_HISTORY_DAYS = 800


def resample_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Convert daily bars to weekly (W-FRI, last valid trading day of week)."""
    df = df_daily.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    agg: dict[str, str] = {}
    if "open" in df.columns:
        agg["open"] = "first"
    if "high" in df.columns:
        agg["high"] = "max"
    if "low" in df.columns:
        agg["low"] = "min"
    agg["close"] = "last"
    if "volume" in df.columns:
        agg["volume"] = "sum"

    weekly = df.resample("W-FRI").agg(agg).dropna(subset=["close"])

    # W-FRI labels each bucket with its Friday. When the current week has not
    # finished, that label is a future date. Record the real last trading day
    # so the report can show an honest "as of" date.
    day_marker = pd.Series(df.index, index=df.index)
    last_trading_day = day_marker.resample("W-FRI").max()
    weekly["last_trading_day"] = last_trading_day.reindex(weekly.index)
    return weekly


def _ma_state(closes: pd.Series) -> dict:
    """Price position relative to SMA20/SMA60, plus the SMA20 slope direction."""
    sma20 = closes.rolling(20).mean()
    sma60 = closes.rolling(60).mean()

    last = float(closes.iloc[-1])
    sma20_last = sma20.iloc[-1]
    sma60_last = sma60.iloc[-1]

    above_sma20 = bool(pd.notna(sma20_last) and last > sma20_last)
    above_sma60 = bool(pd.notna(sma60_last) and last > sma60_last)

    # Slope measured against 5 bars back rather than the previous bar, so a
    # single noisy print does not flip the direction.
    sma20_rising = False
    if len(sma20.dropna()) >= 6:
        prev = sma20.iloc[-6]
        if pd.notna(prev) and pd.notna(sma20_last):
            sma20_rising = bool(sma20_last > prev)

    return {
        "above_sma20": above_sma20,
        "above_sma60": above_sma60,
        "sma20_rising": sma20_rising,
    }


def analyze_timeframe(
    df: pd.DataFrame,
    *,
    lookback: int,
    window: int,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> dict | None:
    """Score MACD state and divergences for one timeframe (daily or weekly)."""
    if df is None or len(df) < slow + signal_period + _MIN_BARS_MARGIN:
        return None

    # compute_indicators mutates in place; copy so callers keep a clean frame.
    work = df.copy()
    compute_indicators(work, fast=fast, slow=slow, signal=signal_period)

    closes = work["close"].astype(float)
    macd_line = work["macd"]
    signal_line = work["signal_line"]
    histogram = work["histogram"]

    bullish, bearish = detect_divergences(work, lookback=lookback, window=window)
    div_types = sorted(
        {
            kind
            for kind, found in (("bullish", bullish), ("bearish", bearish))
            if found is not None
        }
    )

    dif = float(macd_line.iloc[-1])
    dea = float(signal_line.iloc[-1])
    hist = float(histogram.iloc[-1])
    hist_prev = float(histogram.iloc[-2]) if len(histogram) >= 2 else float("nan")

    # Golden/dead cross: the sign of (DIF - DEA) flipped on the latest bar.
    cross = None
    if len(macd_line) >= 2:
        prev_diff = macd_line.iloc[-2] - signal_line.iloc[-2]
        curr_diff = dif - dea
        if pd.notna(prev_diff):
            if prev_diff <= 0 < curr_diff:
                cross = "golden"
            elif prev_diff >= 0 > curr_diff:
                cross = "dead"

    hist_direction = None
    if pd.notna(hist_prev):
        hist_direction = "expanding" if abs(hist) > abs(hist_prev) else "shrinking"

    ma = _ma_state(closes)

    # Score: > 0 leans bullish, < 0 leans bearish.
    score = 0.0
    score += 1.0 if dif > dea else -1.0          # MACD alignment
    score += 0.5 if dif > 0 else -0.5            # above/below zero line
    score += 0.5 if ma["above_sma20"] else -0.5
    score += 0.5 if ma["above_sma60"] else -0.5
    score += 0.5 if ma["sma20_rising"] else -0.5
    if "bearish" in div_types:
        score -= 1.0
    if "bullish" in div_types:
        score += 1.0

    # Weekly frames carry the real last trading day so an unfinished week is
    # not reported as its future Friday label.
    if "last_trading_day" in work.columns and pd.notna(work["last_trading_day"].iloc[-1]):
        last_date = pd.Timestamp(work["last_trading_day"].iloc[-1])
    else:
        last_date = work.index[-1]

    return {
        "bars": len(work),
        "last_date": last_date.strftime("%Y-%m-%d"),
        "period_incomplete": bool(last_date < work.index[-1]),
        "close": float(closes.iloc[-1]),
        "pct_change": (
            float((closes.iloc[-1] / closes.iloc[-2] - 1) * 100)
            if len(closes) >= 2
            else float("nan")
        ),
        "dif": dif,
        "dea": dea,
        "hist": hist,
        "hist_direction": hist_direction,
        "cross": cross,
        "above_zero": dif > 0,
        "bullish_alignment": dif > dea,
        "divergences": div_types,
        **ma,
        "score": score,
    }


def timeframe_phrase(tf: dict) -> str:
    """Compress a single timeframe's state into one readable sentence."""
    zone = "above zero" if tf["above_zero"] else "below zero"
    if tf["bullish_alignment"]:
        parts = [f"MACD above signal ({zone})"]
    else:
        parts = [f"MACD below signal ({zone})"]

    if tf["cross"] == "golden":
        parts.append("just crossed up")
    elif tf["cross"] == "dead":
        parts.append("just crossed down")

    if tf["hist_direction"] == "expanding":
        parts.append("histogram expanding" if tf["hist"] > 0 else "negative histogram expanding")
    elif tf["hist_direction"] == "shrinking":
        parts.append("histogram contracting")

    sma20_txt = "above SMA20" if tf["above_sma20"] else "below SMA20"
    sma60_txt = "above SMA60" if tf["above_sma60"] else "below SMA60"
    parts.append(f"{sma20_txt}, {sma60_txt}")
    parts.append("SMA20 rising" if tf["sma20_rising"] else "SMA20 flat/falling")

    if "bearish" in tf["divergences"]:
        parts.append("! bearish divergence")
    if "bullish" in tf["divergences"]:
        parts.append("* bullish divergence")

    return "; ".join(parts)


def verdict_from_score(score: float) -> str:
    if score >= 2.5:
        return "Bullish"
    if score >= 0.8:
        return "Leaning bullish"
    if score > -0.8:
        return "Neutral / choppy"
    if score > -2.5:
        return "Leaning bearish"
    return "Bearish"


def analyze_market_trend(
    indexes: list[tuple[str, str]] | None = None,
    *,
    period: int = 400,
    daily_lookback: int = 60,
    weekly_lookback: int = 52,
    daily_window: int = 3,
    weekly_window: int = 2,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> dict:
    """Analyze daily and weekly MACD for each broad-market proxy.

    Returns:
        dict with keys:
          ``indexes``        list of per-index entries (daily/weekly/score/verdict)
          ``overall_score``  weighted average across indexes
          ``overall_verdict`` text verdict for ``overall_score``
          ``errors``         indexes that could not be fetched or scored
    """
    targets = indexes if indexes is not None else DEFAULT_INDEXES

    entries: list[dict] = []
    errors: list[dict] = []

    for symbol, name in targets:
        # One long fetch: the weekly MACD needs ~160 weekly bars (52-week
        # lookback + warmup, see us_macd_weekly._MIN_WEEKLY_BARS); the daily
        # timeframe keeps its usual window, sliced from the same frame. Until
        # 2026-10-12 both came from 400 daily bars (~84 weekly).
        try:
            df_long = fetch_data(symbol, period=max(period, WEEKLY_HISTORY_DAYS))
        except Exception as exc:
            logger.warning("%s (%s): index fetch failed: %s", symbol, name, exc)
            errors.append({"symbol": symbol, "name": name, "error": str(exc)})
            continue

        if df_long is None or df_long.empty:
            logger.warning("%s (%s): no index data", symbol, name)
            errors.append({"symbol": symbol, "name": name, "error": "no_data"})
            continue
        df_daily = df_long.tail(period)

        daily = analyze_timeframe(
            df_daily,
            lookback=daily_lookback,
            window=daily_window,
            fast=fast,
            slow=slow,
            signal_period=signal_period,
        )

        weekly_bars = resample_weekly(df_long)
        weekly = analyze_timeframe(
            weekly_bars,
            lookback=weekly_lookback,
            window=weekly_window,
            fast=fast,
            slow=slow,
            signal_period=signal_period,
        ) if len(weekly_bars) >= MIN_WEEKLY_MACD_BARS else None

        if daily is None and weekly is None:
            errors.append({"symbol": symbol, "name": name, "error": "insufficient_data"})
            continue

        weighted = 0.0
        weight_sum = 0.0
        if weekly is not None:
            weighted += weekly["score"] * _WEEKLY_WEIGHT
            weight_sum += _WEEKLY_WEIGHT
        if daily is not None:
            weighted += daily["score"] * _DAILY_WEIGHT
            weight_sum += _DAILY_WEIGHT
        score = weighted / weight_sum if weight_sum else 0.0

        entries.append(
            {
                "symbol": symbol,
                "name": name,
                "daily": daily,
                "weekly": weekly,
                "score": score,
                "verdict": verdict_from_score(score),
            }
        )

    overall_score = (
        sum(e["score"] for e in entries) / len(entries) if entries else 0.0
    )

    return {
        "indexes": entries,
        "overall_score": overall_score,
        "overall_verdict": verdict_from_score(overall_score),
        "errors": errors,
    }


def collect_divergent_indexes(trend: dict | None) -> tuple[list[str], list[str]]:
    """Return ``(bearish, bullish)`` labels like ``"S&P 500 (weekly)"``.

    Shared by the plain-text and HTML renderers so the two can never disagree
    about which indexes are flagged.
    """
    bearish: list[str] = []
    bullish: list[str] = []

    for entry in (trend or {}).get("indexes") or []:
        for tf_name, tf in (("weekly", entry.get("weekly")), ("daily", entry.get("daily"))):
            if not tf:
                continue
            label = f"{entry['name']} ({tf_name})"
            if "bearish" in tf.get("divergences", []):
                bearish.append(label)
            if "bullish" in tf.get("divergences", []):
                bullish.append(label)

    return bearish, bullish


def format_market_trend_lines(trend: dict) -> list[str]:
    """Render analyze_market_trend output as plain-text email body lines."""
    entries = (trend or {}).get("indexes") or []
    lines = ["=== Market Trend (MACD daily + weekly) ==="]

    if not entries:
        lines.append("  Index data unavailable; no market verdict this run.")
        lines.append("")
        return lines

    lines.append(
        f"  Overall: {trend['overall_verdict']}"
        f" (weighted score {trend['overall_score']:+.2f}; weekly outweighs daily)"
    )
    lines.append("")

    for entry in entries:
        weekly = entry.get("weekly")
        daily = entry.get("daily")

        header = f"  {entry['name']} ({entry['symbol']}) | {entry['verdict']}"
        if daily:
            header += f"  close {daily['close']:.2f}"
            if pd.notna(daily["pct_change"]):
                header += f" ({daily['pct_change']:+.2f}%)"
            header += f"  as of {daily['last_date']}"
        lines.append(header)

        if weekly:
            note = " (week in progress)" if weekly.get("period_incomplete") else ""
            lines.append(f"      Weekly{note}: {timeframe_phrase(weekly)}")
        else:
            lines.append("      Weekly: insufficient data")

        if daily:
            lines.append(f"      Daily: {timeframe_phrase(daily)}")
        else:
            lines.append("      Daily: insufficient data")

    bearish, bullish = collect_divergent_indexes(trend)
    if bearish or bullish:
        lines.append("")
        if bearish:
            lines.append(f"  ! Bearish divergence: {', '.join(bearish)}")
        if bullish:
            lines.append(f"  * Bullish divergence: {', '.join(bullish)}")

    errors = trend.get("errors") or []
    if errors:
        lines.append("")
        lines.append(
            "  (Not included, fetch failed: "
            + ", ".join(e["name"] for e in errors)
            + ")"
        )

    lines.append("")
    return lines
