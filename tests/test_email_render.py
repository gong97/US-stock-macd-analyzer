"""Tests for the HTML email renderer."""

from __future__ import annotations

import html as html_lib

import pytest

from us_email_render import (
    MACD_EVIDENCE,
    _MUTED,
    _NEG,
    _POS,
    parse_signed_percent,
    render_divergence_list_html,
    render_email_html,
    render_market_trend_html,
    render_summary_html,
    render_ticker_row_html,
    signed_color,
)


# ── Percent parsing / colour ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,expected",
    [
        ("+9.3%(R2 18 b0.47)", 9.3),
        ("-12%", -12.0),
        ("−18%", -18.0),      # Unicode minus
        ("＋5%", 5.0),         # fullwidth plus
        ("about -13% to -18%", -13.0),
        ("no number here", None),
        ("", None),
    ],
)
def test_parse_signed_percent(text: str, expected: float | None) -> None:
    assert parse_signed_percent(text) == expected


def test_signed_color_uses_sign() -> None:
    assert signed_color("+5%") == _POS
    assert signed_color("-5%") == _NEG


def test_signed_color_can_invert_polarity() -> None:
    assert signed_color("-5%", positive_is_good=False) == _POS


def test_signed_color_is_neutral_when_unparseable() -> None:
    """Never guess a colour from text that carries no number."""
    from us_email_render import _MUTED

    assert signed_color("n/a") == _MUTED
    assert signed_color("0%") == _MUTED


# ── Summary panel ────────────────────────────────────────────────────────────


def test_summary_renders_all_counters() -> None:
    html = render_summary_html(
        {
            "total": 20,
            "ok": 19,
            "failed": 1,
            "with_divergence": 3,
            "buy_triggered": 2,
            "sell_triggered": 0,
        },
        "2026-08-05 09:30",
    )

    for label in ("Tickers", "OK", "Failed", "Divergences (ref)", "MACD buy (ref)", "MACD sell (ref)"):
        assert label in html
    assert "2026-08-05 09:30" in html


def test_summary_keeps_macd_counts_grey() -> None:
    """MACD signals are reference only: a green or red count reads as a call to act."""
    html = render_summary_html({"with_divergence": 3, "buy_triggered": 2, "sell_triggered": 1}, "")
    assert _POS not in html
    assert _NEG not in html


def test_summary_empty_returns_blank() -> None:
    assert render_summary_html({}, "2026-08-05") == ""


# ── Market trend panel ───────────────────────────────────────────────────────


def _trend(divergences: list[str] | None = None, verdict: str = "Bullish") -> dict:
    return {
        "overall_verdict": verdict,
        "overall_score": 1.5,
        "indexes": [
            {
                "symbol": "SPY",
                "name": "S&P 500",
                "verdict": verdict,
                "score": 1.5,
                "daily": {
                    "close": 500.0,
                    "pct_change": 0.8,
                    "divergences": divergences or [],
                    "bullish_alignment": True,
                    "above_zero": True,
                    "cross": None,
                    "hist": 1.0,
                    "hist_direction": "expanding",
                    "above_sma20": True,
                    "above_sma60": True,
                    "sma20_rising": True,
                    "period_incomplete": False,
                },
                "weekly": None,
            }
        ],
        "errors": [],
    }


def test_market_trend_banner_calls_out_bearish_divergence() -> None:
    html = render_market_trend_html(_trend(divergences=["bearish"]))
    assert "Bearish divergence" in html
    assert _NEG in html


def test_market_trend_states_when_there_is_no_divergence() -> None:
    html = render_market_trend_html(_trend())
    assert "No divergences" in html


def test_market_trend_verdict_colour_follows_direction() -> None:
    assert _POS in render_market_trend_html(_trend(verdict="Bullish"))
    assert _NEG in render_market_trend_html(_trend(verdict="Bearish"))


def test_market_trend_shows_insufficient_data_for_missing_timeframe() -> None:
    html = render_market_trend_html(_trend())
    assert "Weekly: insufficient data" in html


def test_market_trend_handles_missing_and_empty_input() -> None:
    assert render_market_trend_html(None) == ""
    empty = render_market_trend_html({"indexes": []})
    assert "unavailable" in empty


# ── Divergence list ──────────────────────────────────────────────────────────


def test_divergence_list_renders_entries() -> None:
    html = render_divergence_list_html(
        [{"ticker": "AAPL", "name": "Apple", "divergences": ["bullish divergence"]}]
    )
    assert "AAPL" in html
    assert "bullish divergence" in html
    assert "(1, reference only)" in html
    assert html_lib.escape(MACD_EVIDENCE) in html


def test_divergence_list_states_when_empty() -> None:
    html = render_divergence_list_html([])
    assert "No divergences found" in html
    assert "reference only" in html


# ── Ticker rows ──────────────────────────────────────────────────────────────


def _row(**kw) -> dict:
    base = {
        "ticker": "AAPL",
        "name": "Apple Inc.",
        "signal": "buy",
        "summary": "ma_cross",
        "danger": None,
        "relative_volume": "1.35",
        "skills_active": "pullback, trend",
        "market_corr": "+9.3%(R2 18 b0.47)",
        "earnings_warning": False,
    }
    base.update(kw)
    return base


def test_ticker_row_shows_key_fields() -> None:
    html = render_ticker_row_html(_row())
    assert "AAPL" in html
    assert "Apple Inc." in html
    assert "R2 18" in html


def test_ticker_row_keeps_macd_signal_off_the_bold_line() -> None:
    """The MACD signal and the weekly confluence that qualifies it are reference only."""
    html = render_ticker_row_html(_row(market_corr=None, confluence="confirmed"))
    muted_detail = html.split(f"color:{_MUTED};font-size:12px", 1)[1]
    assert "MACD (reference only): buy (ma_cross), weekly confirms" in muted_detail
    assert "Signal " not in html


def test_ticker_row_has_no_score_or_buy_label() -> None:
    """Retired 2026-09-29: no measurable edge on US large caps (scripts/skill_eval.py)."""
    html = render_ticker_row_html(_row(composite_score="4.20", signal_label="Strong Buy"))
    for gone in ("4.20", "Score", "Label:", "Strong Buy", "Watch", "Final"):
        assert gone not in html


def test_ticker_row_shows_the_danger_label() -> None:
    from signal_detector import EXTREME_DANGER_LABEL

    html = render_ticker_row_html(_row(danger=EXTREME_DANGER_LABEL))
    assert "Extreme Danger" in html
    assert "Extreme Danger" not in render_ticker_row_html(_row())


def test_ticker_row_flags_earnings() -> None:
    assert "earnings" in render_ticker_row_html(_row(earnings_warning=True))
    assert "earnings" not in render_ticker_row_html(_row(earnings_warning=False))


def test_ticker_row_omits_correlation_when_absent() -> None:
    html = render_ticker_row_html(_row(market_corr=None))
    assert "Excess" not in html


def test_ticker_row_escapes_html_in_names() -> None:
    """Ticker names are external input and must not inject markup."""
    html = render_ticker_row_html(_row(name="<script>alert(1)</script>"))
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


# ── Full document ────────────────────────────────────────────────────────────


def test_render_email_html_includes_every_panel() -> None:
    html = render_email_html(
        body_lines=["plain text tail"],
        ticker_rows=[_row()],
        summary={"total": 1, "ok": 1, "failed": 0, "with_divergence": 1,
                 "buy_triggered": 1, "sell_triggered": 0},
        market_trend=_trend(),
        divergence_items=[{"ticker": "AAPL", "name": "Apple",
                           "divergences": ["bullish divergence"]}],
        generated_on="2026-08-05 09:30",
        attachments=["macd-report-run-1.pdf"],
    )

    assert "US Stock MACD Analyzer" in html
    assert "Market Trend" in html
    assert "Tickers With Divergences" in html
    assert "Per-Ticker Detail" in html
    assert "macd-report-run-1.pdf" in html
    assert "plain text tail" in html


def test_render_email_html_escapes_the_plain_text_tail() -> None:
    html = render_email_html(body_lines=["<b>raw</b>"], ticker_rows=[])
    assert "&lt;b&gt;raw&lt;/b&gt;" in html


def test_render_email_html_works_with_no_data() -> None:
    html = render_email_html(body_lines=[], ticker_rows=[])
    assert html.startswith("<div")
    assert html.endswith("</div>")


# ── ML overlay notice ─────────────────────────────────────────────────────────


def test_failed_ml_overlay_is_shown_prominently() -> None:
    """Switched on but not applied: the rows look as if it were off, so this is the only trace."""
    from us_email_render import render_email_html

    notice = "ML overlay NOT APPLIED (stale): predictions end 2026-08-08, 51 days ago (limit 30)"
    html_out = render_email_html([], [], summary={"total": 1}, ml_notice=notice)

    assert "NOT APPLIED" in html_out
    assert "font-weight:700" in html_out.split("NOT APPLIED")[0].rsplit("<div", 1)[-1]


def test_no_ml_notice_when_overlay_is_off() -> None:
    from us_email_render import render_email_html

    assert "ML overlay" not in render_email_html([], [], summary={"total": 1})


def test_plain_text_body_carries_the_ml_notice() -> None:
    from us_macd_webapp import build_email_body_lines, build_report_summary

    notice = "ML overlay NOT APPLIED (missing): pred_broad.pkl does not exist"
    lines = build_email_body_lines([], "run", build_report_summary([]), ml_notice=notice)
    assert notice in lines[:6]
    assert not any(
        "ML overlay" in line
        for line in build_email_body_lines([], "run", build_report_summary([]))
    )
