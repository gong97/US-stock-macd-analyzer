"""Tests for signal funnel diagnostics and the freshness window."""

from __future__ import annotations

from datetime import date, timedelta

from us_signal_funnel import (
    SIGNAL_FRESHNESS_DAYS,
    build_signal_funnel,
    filter_fresh_signals,
    format_signal_funnel_lines,
    freshness_cutoff,
    signal_is_recent,
)

TODAY = date(2026, 8, 5)


def _iso(days_ago: int) -> str:
    return (TODAY - timedelta(days=days_ago)).isoformat()


def _result(ticker: str, buy: dict | None = None, sells: list | None = None, **kw) -> dict:
    base = {
        "ticker": ticker,
        "name": f"{ticker} Inc.",
        "error": None,
        "has_bullish_divergence": False,
        "has_bearish_divergence": False,
        "buy_signal": buy,
        "sell_signals": sells or [],
    }
    base.update(kw)
    return base


# ── Freshness ────────────────────────────────────────────────────────────────


def test_recent_trigger_is_kept() -> None:
    signal = {"trigger_type": "ma_cross", "trigger_date": _iso(3)}
    assert signal_is_recent(signal, freshness_cutoff(TODAY)) is True


def test_stale_trigger_is_dropped() -> None:
    signal = {"trigger_type": "ma_cross", "trigger_date": _iso(SIGNAL_FRESHNESS_DAYS + 5)}
    assert signal_is_recent(signal, freshness_cutoff(TODAY)) is False


def test_trigger_exactly_at_window_edge_is_kept() -> None:
    signal = {"trigger_type": "ma_cross", "trigger_date": _iso(SIGNAL_FRESHNESS_DAYS)}
    assert signal_is_recent(signal, freshness_cutoff(TODAY)) is True


def test_pending_signals_never_age_out() -> None:
    """Pending/prereq_failed describe current state, so they have no age."""
    cutoff = freshness_cutoff(TODAY)
    assert signal_is_recent({"trigger_type": "pending", "trigger_date": None}, cutoff)
    assert signal_is_recent({"trigger_type": "prereq_failed"}, cutoff)


def test_unparseable_date_is_kept_rather_than_silently_dropped() -> None:
    signal = {"trigger_type": "ma_cross", "trigger_date": "not-a-date"}
    assert signal_is_recent(signal, freshness_cutoff(TODAY)) is True


def test_filter_removes_stale_and_preserves_input() -> None:
    fresh_buy = {"trigger_type": "ma_cross", "trigger_date": _iso(2)}
    stale_sell = {
        "trigger_type": "break_sma5",
        "trigger_date": _iso(SIGNAL_FRESHNESS_DAYS + 10),
    }
    results = [_result("AAPL", buy=fresh_buy, sells=[stale_sell])]

    filtered = filter_fresh_signals(results, today=TODAY)

    assert filtered[0]["buy_signal"] == fresh_buy
    assert filtered[0]["sell_signals"] == []
    # Original must be untouched: the funnel needs it to count what was dropped.
    assert results[0]["sell_signals"] == [stale_sell]


# ── Funnel ───────────────────────────────────────────────────────────────────


def test_funnel_counts_each_stage() -> None:
    results = [
        _result(
            "AAPL",
            has_bullish_divergence=True,
            buy={"trigger_type": "ma_cross", "trigger_date": _iso(1)},
        ),
        _result(
            "MSFT",
            has_bearish_divergence=True,
            buy={"trigger_type": "pending"},
            sells=[{"trigger_type": "prereq_failed", "reason": "position (near low) | RSI"}],
        ),
        _result("FAIL", error="fetch failed"),
    ]

    funnel = build_signal_funnel(results, filter_fresh_signals(results, today=TODAY))

    assert funnel["total"] == 3
    assert funnel["ok"] == 2
    assert funnel["with_bullish_div"] == 1
    assert funnel["with_bearish_div"] == 1
    assert funnel["buy"]["triggered"] == 1
    assert funnel["buy"]["pending"] == 1
    assert funnel["sell"]["prereq_failed"] == 1


def test_funnel_splits_blocker_reasons_and_strips_parentheses() -> None:
    results = [
        _result(
            "AAPL",
            buy={"trigger_type": "prereq_failed", "reason": "position (near low) | RSI new low"},
        ),
        _result("MSFT", buy={"trigger_type": "prereq_failed", "reason": "position (mid) "}),
    ]

    funnel = build_signal_funnel(results, filter_fresh_signals(results, today=TODAY))

    # Parenthetical detail is merged so the same blocker aggregates.
    assert funnel["blockers"]["position"] == 2
    assert funnel["blockers"]["RSI new low"] == 1


def test_funnel_reports_signals_lost_to_freshness() -> None:
    """The key diagnostic: signals fired but were too old to report."""
    stale = {"trigger_type": "ma_cross", "trigger_date": _iso(SIGNAL_FRESHNESS_DAYS + 1)}
    results = [_result("AAPL", buy=stale)]

    funnel = build_signal_funnel(results, filter_fresh_signals(results, today=TODAY))

    assert funnel["buy"]["triggered"] == 1
    assert funnel["stale_dropped"] == 1

    lines = "\n".join(format_signal_funnel_lines(funnel))
    assert "freshness window" in lines
    assert str(SIGNAL_FRESHNESS_DAYS) in lines


def test_funnel_reports_no_drop_when_all_signals_are_fresh() -> None:
    results = [_result("AAPL", buy={"trigger_type": "ma_cross", "trigger_date": _iso(1)})]

    funnel = build_signal_funnel(results, filter_fresh_signals(results, today=TODAY))

    assert funnel["stale_dropped"] == 0
    assert "freshness window" not in "\n".join(format_signal_funnel_lines(funnel))


def test_format_returns_nothing_when_every_ticker_failed() -> None:
    results = [_result("AAPL", error="boom")]
    funnel = build_signal_funnel(results, results)
    assert format_signal_funnel_lines(funnel) == []


def test_format_renders_all_stages() -> None:
    results = [
        _result("AAPL", has_bullish_divergence=True, buy={"trigger_type": "pending"}),
    ]
    funnel = build_signal_funnel(results, filter_fresh_signals(results, today=TODAY))

    text = "\n".join(format_signal_funnel_lines(funnel))

    assert "Scanned 1" in text
    assert "bullish divergence 1" in text
    assert "pending 1" in text
