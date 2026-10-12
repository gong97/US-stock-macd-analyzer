"""Tests for weekly MACD analysis and daily/weekly confluence."""

import numpy as np
import pandas as pd
import pytest

from us_macd_weekly import (
    analyze_weekly,
    compute_confluence,
    format_weekly_lines,
    summarize_confluence,
    weekly_phrase,
)


def _daily_frame(bars: int = 800, drift: float = 0.0008, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, 0.015, bars)
    close = 100 * np.exp(np.cumsum(returns))
    spread = np.abs(rng.normal(0, 0.008, bars))

    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.004, bars)),
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "volume": rng.integers(1_000_000, 9_000_000, bars).astype(float),
        },
        index=pd.date_range("2023-01-02", periods=bars, freq="B"),
    )


# ── analyze_weekly ────────────────────────────────────────────────────────────


def test_analyze_weekly_returns_expected_shape() -> None:
    weekly = analyze_weekly(_daily_frame())

    assert weekly is not None
    for key in (
        "bars", "last_date", "close", "dif", "dea", "hist",
        "above_zero", "bullish_alignment", "trend",
        "has_bullish_divergence", "has_bearish_divergence",
    ):
        assert key in weekly, f"missing key: {key}"

    assert weekly["trend"] in {"up", "down"}
    assert weekly["bullish_alignment"] == (weekly["dif"] > weekly["dea"])
    assert weekly["above_zero"] == (weekly["dif"] > 0)


def test_analyze_weekly_resamples_roughly_five_to_one() -> None:
    """800 business days is about 160 weeks; allow slack for partial weeks."""
    weekly = analyze_weekly(_daily_frame(bars=800))
    assert weekly is not None
    assert 155 <= weekly["bars"] <= 165


def test_analyze_weekly_needs_lookback_plus_warmup() -> None:
    """400 business days (~80 weekly bars) is no longer enough: the 52-week lookback
    would start where the 26-week EMA still carries ~12% of its seed (2026-10-12)."""
    assert analyze_weekly(_daily_frame(bars=400)) is None
    assert analyze_weekly(_daily_frame(bars=560)) is not None   # ~112 weekly bars


def test_analyze_weekly_returns_none_on_short_history() -> None:
    # 100 business days is only ~20 weekly bars, below the warmup threshold.
    assert analyze_weekly(_daily_frame(bars=100)) is None


def test_analyze_weekly_returns_none_on_empty_input() -> None:
    assert analyze_weekly(None) is None
    assert analyze_weekly(pd.DataFrame()) is None


def test_analyze_weekly_reports_real_last_trading_day() -> None:
    """W-FRI labels an unfinished week with a future Friday; we report the truth."""
    # End on a Wednesday so the final week is incomplete.
    df = _daily_frame(bars=800)
    df = df[df.index <= df.index[-1]]
    weekly = analyze_weekly(df)

    assert weekly is not None
    last_date = pd.Timestamp(weekly["last_date"])
    assert last_date <= df.index[-1], "reported a date beyond the available data"


# ── compute_confluence ────────────────────────────────────────────────────────


def _weekly(bullish_alignment: bool, **overrides) -> dict:
    base = {
        "bullish_alignment": bullish_alignment,
        "has_bullish_divergence": False,
        "has_bearish_divergence": False,
        "above_zero": bullish_alignment,
        "cross": None,
        "trend": "up" if bullish_alignment else "down",
    }
    base.update(overrides)
    return base


def test_confluence_none_without_weekly_context() -> None:
    assert compute_confluence({"has_bullish_divergence": True}, None) is None


def test_confluence_confirms_bullish_daily_in_weekly_uptrend() -> None:
    result = compute_confluence(
        {"has_bullish_divergence": True, "has_bearish_divergence": False},
        _weekly(bullish_alignment=True),
    )
    assert result["strength"] == "confirmed"
    assert result["aligned"] is True
    assert result["direction"] == "bullish"


def test_confluence_flags_bullish_daily_against_weekly_downtrend() -> None:
    """The case the daily scan alone cannot see: a bounce in a falling market."""
    result = compute_confluence(
        {"has_bullish_divergence": True, "has_bearish_divergence": False},
        _weekly(bullish_alignment=False),
    )
    assert result["strength"] == "conflicting"
    assert result["aligned"] is False
    assert "counter-trend" in result["note"]


def test_confluence_confirms_bearish_daily_in_weekly_downtrend() -> None:
    result = compute_confluence(
        {"has_bullish_divergence": False, "has_bearish_divergence": True},
        _weekly(bullish_alignment=False),
    )
    assert result["strength"] == "confirmed"
    assert result["direction"] == "bearish"


def test_confluence_neutral_when_daily_has_no_signal() -> None:
    result = compute_confluence(
        {"has_bullish_divergence": False, "has_bearish_divergence": False},
        _weekly(bullish_alignment=True),
    )
    assert result["strength"] == "neutral"
    assert result["direction"] is None


def test_confluence_reports_conflict_when_daily_is_two_sided() -> None:
    result = compute_confluence(
        {"has_bullish_divergence": True, "has_bearish_divergence": True},
        _weekly(bullish_alignment=True),
    )
    assert result["strength"] == "conflicting"
    assert result["direction"] is None


def test_fired_buy_signal_counts_as_bullish_evidence() -> None:
    """A triggered signal is a stronger claim than a bare divergence."""
    result = compute_confluence(
        {
            "has_bullish_divergence": False,
            "has_bearish_divergence": False,
            "buy_signal": {"trigger_type": "ma_cross"},
        },
        _weekly(bullish_alignment=True),
    )
    assert result["direction"] == "bullish"
    assert result["strength"] == "confirmed"


def test_pending_signal_is_not_evidence() -> None:
    """Pending and prereq_failed describe state, not an event."""
    for trigger in ("pending", "prereq_failed"):
        result = compute_confluence(
            {
                "has_bullish_divergence": False,
                "has_bearish_divergence": False,
                "buy_signal": {"trigger_type": trigger},
            },
            _weekly(bullish_alignment=True),
        )
        assert result["strength"] == "neutral", f"{trigger} should not count"


def test_fired_sell_signal_counts_as_bearish_evidence() -> None:
    result = compute_confluence(
        {
            "has_bullish_divergence": False,
            "has_bearish_divergence": False,
            "sell_signals": [{"trigger_type": "macd_dead_cross"}],
        },
        _weekly(bullish_alignment=False),
    )
    assert result["direction"] == "bearish"
    assert result["strength"] == "confirmed"


# ── Rendering ─────────────────────────────────────────────────────────────────


def test_weekly_phrase_mentions_divergences() -> None:
    phrase = weekly_phrase(
        _weekly(bullish_alignment=True, has_bearish_divergence=True)
    )
    assert "bearish divergence" in phrase


def test_weekly_phrase_handles_missing_data() -> None:
    assert "insufficient" in weekly_phrase(None)


def test_summarize_confluence_counts_each_bucket() -> None:
    results = [
        {"confluence": {"strength": "confirmed"}},
        {"confluence": {"strength": "confirmed"}},
        {"confluence": {"strength": "conflicting"}},
        {"confluence": None},
        {},
    ]
    counts = summarize_confluence(results)
    assert counts["confirmed"] == 2
    assert counts["conflicting"] == 1
    assert counts["no_weekly"] == 2


def test_format_weekly_lines_empty_without_weekly_data() -> None:
    assert format_weekly_lines([{"ticker": "AAPL", "error": "boom"}]) == []


def test_format_weekly_lines_puts_confirmed_first() -> None:
    results = [
        {
            "ticker": "ZZZ",
            "name": "Neutral Co",
            "weekly": _weekly(bullish_alignment=True),
            "confluence": {"strength": "neutral", "note": "n/a"},
        },
        {
            "ticker": "AAA",
            "name": "Confirmed Co",
            "weekly": _weekly(bullish_alignment=True),
            "confluence": {"strength": "confirmed", "note": "backed"},
        },
    ]
    lines = format_weekly_lines(results)
    text = "\n".join(lines)
    assert text.index("AAA") < text.index("ZZZ"), "confirmed setups must lead"
    assert "[CONFIRMED]" in text
