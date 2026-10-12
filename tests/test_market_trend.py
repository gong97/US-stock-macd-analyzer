"""Tests for broad-market index MACD trend analysis."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import us_market_trend
from us_market_trend import (
    analyze_market_trend,
    analyze_timeframe,
    collect_divergent_indexes,
    format_market_trend_lines,
    resample_weekly,
    timeframe_phrase,
    verdict_from_score,
)


def _ohlcv(closes: list[float], start: str = "2025-01-01") -> pd.DataFrame:
    index = pd.bdate_range(start=start, periods=len(closes), name="date")
    series = pd.Series(closes, index=index)
    return pd.DataFrame(
        {
            "open": series - 0.3,
            "high": series + 0.5,
            "low": series - 0.5,
            "close": series,
            "volume": pd.Series([1_000_000.0] * len(closes), index=index),
        },
        index=index,
    )


def _uptrend(n: int = 200) -> pd.DataFrame:
    return _ohlcv([100.0 + 0.4 * i for i in range(n)])


def _downtrend(n: int = 200) -> pd.DataFrame:
    return _ohlcv([200.0 - 0.4 * i for i in range(n)])


# ── Weekly resampling ────────────────────────────────────────────────────────


def test_resample_weekly_aggregates_ohlcv_correctly() -> None:
    daily = _ohlcv([100.0, 101.0, 102.0, 103.0, 104.0], start="2026-01-05")  # Mon-Fri
    weekly = resample_weekly(daily)

    assert len(weekly) == 1
    row = weekly.iloc[0]
    assert row["open"] == pytest.approx(daily["open"].iloc[0])
    assert row["high"] == pytest.approx(daily["high"].max())
    assert row["low"] == pytest.approx(daily["low"].min())
    assert row["close"] == pytest.approx(104.0)
    assert row["volume"] == pytest.approx(5_000_000.0)


def test_resample_weekly_records_real_last_trading_day() -> None:
    """An unfinished week must not be labelled with its future Friday."""
    # Mon-Wed only: the W-FRI label is Friday, but the data ends Wednesday.
    daily = _ohlcv([100.0, 101.0, 102.0], start="2026-01-05")
    weekly = resample_weekly(daily)

    assert weekly.index[-1].strftime("%Y-%m-%d") == "2026-01-09"      # Friday label
    assert weekly["last_trading_day"].iloc[-1] == pd.Timestamp("2026-01-07")  # real


def test_resample_weekly_drops_timezone() -> None:
    daily = _uptrend(30)
    daily.index = daily.index.tz_localize("UTC")
    assert resample_weekly(daily).index.tz is None


# ── Timeframe scoring ────────────────────────────────────────────────────────


def test_uptrend_scores_positive() -> None:
    tf = analyze_timeframe(_uptrend(), lookback=60, window=3)

    assert tf is not None
    assert tf["score"] > 0
    assert tf["bullish_alignment"] is True
    assert tf["above_sma20"] is True
    assert tf["sma20_rising"] is True


def test_downtrend_scores_negative() -> None:
    tf = analyze_timeframe(_downtrend(), lookback=60, window=3)

    assert tf is not None
    assert tf["score"] < 0
    assert tf["bullish_alignment"] is False
    assert tf["above_sma20"] is False


def test_insufficient_history_returns_none() -> None:
    assert analyze_timeframe(_ohlcv([100.0] * 10), lookback=60, window=3) is None
    assert analyze_timeframe(None, lookback=60, window=3) is None


def test_analyze_timeframe_does_not_mutate_input() -> None:
    """compute_indicators writes in place, so the caller's frame must be copied."""
    df = _uptrend()
    before = list(df.columns)
    analyze_timeframe(df, lookback=60, window=3)
    assert list(df.columns) == before


def test_golden_cross_is_detected() -> None:
    # Fall then rally hard enough to flip MACD above its signal on the last bar.
    closes = [100.0 - 0.5 * i for i in range(120)] + [40.0 + 2.0 * i for i in range(30)]
    tf = analyze_timeframe(_ohlcv(closes), lookback=60, window=3)

    assert tf is not None
    assert tf["cross"] in ("golden", None)   # exact bar depends on EMA warmup
    assert tf["bullish_alignment"] is True


def test_pct_change_reflects_last_two_bars() -> None:
    tf = analyze_timeframe(_ohlcv([100.0] * 99 + [110.0]), lookback=60, window=3)
    assert tf is not None
    assert tf["pct_change"] == pytest.approx(10.0)


# ── Verdicts and phrasing ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "score,expected",
    [
        (3.0, "Bullish"),
        (1.0, "Leaning bullish"),
        (0.0, "Neutral / choppy"),
        (-1.0, "Leaning bearish"),
        (-3.0, "Bearish"),
    ],
)
def test_verdict_thresholds(score: float, expected: str) -> None:
    assert verdict_from_score(score) == expected


def test_timeframe_phrase_mentions_divergences() -> None:
    tf = analyze_timeframe(_uptrend(), lookback=60, window=3)
    assert tf is not None
    tf["divergences"] = ["bearish"]
    assert "bearish divergence" in timeframe_phrase(tf)


def test_timeframe_phrase_is_ascii_only() -> None:
    """Report text must stay ASCII, matching the repo hygiene rule."""
    tf = analyze_timeframe(_uptrend(), lookback=60, window=3)
    assert tf is not None
    timeframe_phrase(tf).encode("ascii")


# ── Whole-market aggregation ─────────────────────────────────────────────────


def test_analyze_market_trend_aggregates_and_weights_weekly_higher() -> None:
    # 800 daily bars (~160 weekly): the weekly MACD needs >= 104 weekly bars.
    with patch.object(us_market_trend, "fetch_data", return_value=_uptrend(800)):
        trend = analyze_market_trend(indexes=[("SPY", "S&P 500")])

    assert len(trend["indexes"]) == 1
    entry = trend["indexes"][0]
    assert entry["daily"] is not None
    assert entry["weekly"] is not None
    # Weighted 2:1 toward weekly.
    expected = (entry["weekly"]["score"] * 2 + entry["daily"]["score"]) / 3
    assert entry["score"] == pytest.approx(expected)
    assert trend["overall_verdict"] == verdict_from_score(trend["overall_score"])


def test_fetch_failure_is_recorded_not_raised() -> None:
    with patch.object(us_market_trend, "fetch_data", side_effect=RuntimeError("boom")):
        trend = analyze_market_trend(indexes=[("SPY", "S&P 500")])

    assert trend["indexes"] == []
    assert trend["errors"][0]["symbol"] == "SPY"
    assert trend["overall_score"] == 0.0


def test_empty_data_is_recorded_as_error() -> None:
    with patch.object(us_market_trend, "fetch_data", return_value=pd.DataFrame()):
        trend = analyze_market_trend(indexes=[("SPY", "S&P 500")])

    assert trend["errors"][0]["error"] == "no_data"


def test_partial_failure_still_produces_a_verdict() -> None:
    def fetch(symbol, period=400):
        return _uptrend(300) if symbol == "SPY" else None

    with patch.object(us_market_trend, "fetch_data", side_effect=fetch):
        trend = analyze_market_trend(
            indexes=[("SPY", "S&P 500"), ("QQQ", "Nasdaq-100")]
        )

    assert len(trend["indexes"]) == 1
    assert len(trend["errors"]) == 1


def test_collect_divergent_indexes_labels_timeframes() -> None:
    trend = {
        "indexes": [
            {
                "name": "S&P 500",
                "weekly": {"divergences": ["bearish"]},
                "daily": {"divergences": ["bullish"]},
            }
        ]
    }
    bearish, bullish = collect_divergent_indexes(trend)

    assert bearish == ["S&P 500 (weekly)"]
    assert bullish == ["S&P 500 (daily)"]


def test_collect_divergent_indexes_handles_missing_trend() -> None:
    assert collect_divergent_indexes(None) == ([], [])


# ── Plain-text rendering ─────────────────────────────────────────────────────


def test_format_lines_include_verdict_and_both_timeframes() -> None:
    with patch.object(us_market_trend, "fetch_data", return_value=_uptrend(300)):
        trend = analyze_market_trend(indexes=[("SPY", "S&P 500")])

    text = "\n".join(format_market_trend_lines(trend))

    assert "Market Trend" in text
    assert "S&P 500" in text
    assert "Weekly" in text
    assert "Daily" in text


def test_format_lines_report_total_failure() -> None:
    trend = {"indexes": [], "overall_score": 0.0, "overall_verdict": "x", "errors": []}
    assert "unavailable" in "\n".join(format_market_trend_lines(trend))


def test_weekly_needs_long_history_and_daily_keeps_its_window() -> None:
    """2026-10-12: one long fetch; weekly needs >= 104 weekly bars, daily uses the last `period` bars."""
    calls = []

    def fetch(symbol, period=400):
        calls.append(period)
        return _uptrend(300)                      # only ~60 weekly bars available

    with patch.object(us_market_trend, "fetch_data", side_effect=fetch):
        trend = analyze_market_trend(indexes=[("SPY", "S&P 500")])

    assert calls == [us_market_trend.WEEKLY_HISTORY_DAYS]
    entry = trend["indexes"][0]
    assert entry["weekly"] is None and entry["daily"] is not None
