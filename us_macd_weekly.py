"""Weekly-timeframe MACD analysis and daily/weekly confluence.

Runs the same divergence machinery as the daily scan against weekly bars, then
reports where the two timeframes agree.

Why confluence is the point of this module: a daily bullish divergence inside a
weekly downtrend is a bounce in a falling market, and a daily signal that lines
up with the weekly trend is a different proposition entirely. The daily scan
alone cannot tell those apart, so it treats both as the same signal. Confluence
is what separates them.

Weekly bars are resampled from daily rather than downloaded separately, so both
timeframes come from a single fetch per ticker and cannot disagree about the
underlying data.
"""

from __future__ import annotations

import logging

import pandas as pd

from us_macd_analyzer import compute_indicators, detect_divergences
from us_market_trend import MIN_WEEKLY_MACD_BARS, WEEKLY_HISTORY_DAYS, resample_weekly

logger = logging.getLogger(__name__)

# Weekly bars are ~5x coarser than daily, so the windows shrink accordingly:
# 52 weekly bars is a year of history, and a tighter extremum window keeps
# swing detection meaningful on the smaller sample.
WEEKLY_LOOKBACK = 52
WEEKLY_WINDOW = 2

# Minimum weekly bars before the analysis is worth running at all (52-week
# lookback + warmup; rule and numbers in us_market_trend.MIN_WEEKLY_MACD_BARS).
# Until 2026-10-12 this was 40 and the report fetched 300 daily bars (~63
# weekly), so the lookback window began where the 26-week EMA's seed still
# carried ~43% of its value.
_MIN_WEEKLY_BARS = MIN_WEEKLY_MACD_BARS


def analyze_weekly(
    df_daily: pd.DataFrame,
    *,
    lookback: int = WEEKLY_LOOKBACK,
    window: int = WEEKLY_WINDOW,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> dict | None:
    """Compute weekly MACD state and divergences from daily bars.

    Returns:
        dict describing the weekly timeframe, or None when there is not enough
        history to say anything.
    """
    if df_daily is None or df_daily.empty:
        return None

    weekly = resample_weekly(df_daily)
    if len(weekly) < _MIN_WEEKLY_BARS:
        logger.debug("weekly analysis skipped: only %d weekly bars", len(weekly))
        return None

    work = weekly.copy()
    compute_indicators(work, fast=fast, slow=slow, signal=signal_period)

    bullish, bearish = detect_divergences(work, lookback=lookback, window=window)

    closes = work["close"].astype(float)
    macd_line = work["macd"]
    signal_line = work["signal_line"]
    histogram = work["histogram"]

    dif = float(macd_line.iloc[-1])
    dea = float(signal_line.iloc[-1])
    hist = float(histogram.iloc[-1])

    cross = None
    if len(macd_line) >= 2:
        prev_diff = macd_line.iloc[-2] - signal_line.iloc[-2]
        if pd.notna(prev_diff):
            curr_diff = dif - dea
            if prev_diff <= 0 < curr_diff:
                cross = "golden"
            elif prev_diff >= 0 > curr_diff:
                cross = "dead"

    # The real last trading day, not the W-FRI bucket label, which is a future
    # date whenever the current week has not closed.
    if "last_trading_day" in work.columns and pd.notna(work["last_trading_day"].iloc[-1]):
        last_date = pd.Timestamp(work["last_trading_day"].iloc[-1])
    else:
        last_date = work.index[-1]

    return {
        "bars": len(work),
        "last_date": last_date.strftime("%Y-%m-%d"),
        "week_incomplete": bool(last_date < work.index[-1]),
        "close": float(closes.iloc[-1]),
        "dif": dif,
        "dea": dea,
        "hist": hist,
        "cross": cross,
        "above_zero": dif > 0,
        "bullish_alignment": dif > dea,
        "has_bullish_divergence": bullish is not None,
        "has_bearish_divergence": bearish is not None,
        "trend": "up" if dif > dea else "down",
    }


def compute_confluence(daily_result: dict, weekly: dict | None) -> dict | None:
    """Compare a daily result against its weekly context.

    Args:
        daily_result: One entry from ``run_analysis`` (needs the divergence
            flags and, optionally, ``buy_signal`` / ``sell_signals``).
        weekly:       Output of :func:`analyze_weekly`, or None.

    Returns:
        dict with keys:
          ``aligned``    True when daily and weekly point the same way
          ``direction``  "bullish" | "bearish" | None
          ``strength``   "confirmed" | "conflicting" | "neutral"
          ``note``       one-line explanation for the report
        None when there is no weekly context to compare against.
    """
    if not weekly:
        return None

    daily_bullish = bool(daily_result.get("has_bullish_divergence"))
    daily_bearish = bool(daily_result.get("has_bearish_divergence"))

    # A fired buy/sell signal is a stronger daily statement than a bare
    # divergence, so it also counts as directional evidence.
    buy = daily_result.get("buy_signal")
    if buy and buy.get("trigger_type") not in (None, "prereq_failed", "pending"):
        daily_bullish = True
    for sell in daily_result.get("sell_signals") or []:
        if sell.get("trigger_type") not in (None, "prereq_failed", "pending"):
            daily_bearish = True

    weekly_up = weekly["bullish_alignment"]

    # Nothing directional on the daily side: report the weekly backdrop only.
    if not daily_bullish and not daily_bearish:
        return {
            "aligned": False,
            "direction": None,
            "strength": "neutral",
            "note": (
                f"No daily signal; weekly MACD is "
                f"{'above' if weekly_up else 'below'} its signal line."
            ),
        }

    # Both directions on the daily is already ambiguous; the weekly cannot fix that.
    if daily_bullish and daily_bearish:
        return {
            "aligned": False,
            "direction": None,
            "strength": "conflicting",
            "note": "Daily shows both bullish and bearish divergence; direction unclear.",
        }

    direction = "bullish" if daily_bullish else "bearish"
    aligned = (direction == "bullish") == weekly_up

    if aligned:
        note = (
            f"Daily {direction} signal is backed by the weekly trend"
            + (" and a weekly divergence in the same direction"
               if (direction == "bullish" and weekly["has_bullish_divergence"])
               or (direction == "bearish" and weekly["has_bearish_divergence"])
               else "")
            + "."
        )
        strength = "confirmed"
    else:
        note = (
            f"Daily {direction} signal runs against the weekly trend "
            f"(weekly MACD {'above' if weekly_up else 'below'} signal) -- "
            "counter-trend, treat with caution."
        )
        strength = "conflicting"

    return {
        "aligned": aligned,
        "direction": direction,
        "strength": strength,
        "note": note,
    }


def weekly_phrase(weekly: dict | None) -> str:
    """One-line description of the weekly state, for the report."""
    if not weekly:
        return "insufficient weekly history"

    zone = "above zero" if weekly["above_zero"] else "below zero"
    parts = [
        f"MACD {'above' if weekly['bullish_alignment'] else 'below'} signal ({zone})"
    ]

    if weekly["cross"] == "golden":
        parts.append("just crossed up")
    elif weekly["cross"] == "dead":
        parts.append("just crossed down")

    if weekly["has_bearish_divergence"]:
        parts.append("! bearish divergence")
    if weekly["has_bullish_divergence"]:
        parts.append("* bullish divergence")

    if weekly.get("week_incomplete"):
        parts.append("week in progress")

    return "; ".join(parts)


def summarize_confluence(results: list[dict]) -> dict:
    """Count confluence outcomes across the scanned universe."""
    counts = {"confirmed": 0, "conflicting": 0, "neutral": 0, "no_weekly": 0}

    for result in results:
        confluence = result.get("confluence")
        if not confluence:
            counts["no_weekly"] += 1
            continue
        counts[confluence["strength"]] = counts.get(confluence["strength"], 0) + 1

    return counts


def format_weekly_lines(results: list[dict]) -> list[str]:
    """Plain-text section covering weekly context and confluence."""
    scored = [r for r in results if r.get("weekly") and not r.get("error")]
    if not scored:
        return []

    counts = summarize_confluence(results)
    lines = [
        "=== Weekly Context & Daily/Weekly Confluence ===",
        f"  Confirmed: {counts['confirmed']}"
        f" | Conflicting: {counts['conflicting']}"
        f" | Neutral: {counts['neutral']}"
        f" | No weekly data: {counts['no_weekly']}",
        "",
    ]

    # Confirmed setups first: those are the ones worth acting on.
    def sort_key(result: dict) -> tuple:
        rank = {"confirmed": 0, "conflicting": 1, "neutral": 2}
        confluence = result.get("confluence") or {}
        return (rank.get(confluence.get("strength"), 3), result.get("ticker", ""))

    for result in sorted(scored, key=sort_key):
        weekly = result["weekly"]
        confluence = result.get("confluence")

        marker = ""
        if confluence:
            marker = {
                "confirmed": " [CONFIRMED]",
                "conflicting": " [CONFLICT]",
            }.get(confluence["strength"], "")

        lines.append(
            f"  {result.get('ticker', '-')} {result.get('name', '')}{marker}"
        )
        lines.append(f"      Weekly: {weekly_phrase(weekly)}")
        if confluence:
            lines.append(f"      {confluence['note']}")

    lines.append("")
    return lines
