"""HTML rendering for the daily email report.

The plain-text report packs every field for a ticker onto one line (composite
score, relative volume, beta, excess return, signal label...), which forces
horizontal scrolling on a phone and buries the numbers that actually decide
whether a name is worth opening.

This module renders the same content with the handful of decision-relevant
fields pulled out and bolded, and everything else demoted to a small second
line. The two versions carry identical information — only the layout differs.

Email clients strip <style> blocks and ignore most modern CSS, so everything
here is inline styles on tables and divs. That is verbose but it is what
survives Gmail, Outlook, and Apple Mail.
"""

from __future__ import annotations

import html
import math
import re

from us_market_trend import collect_divergent_indexes, timeframe_phrase
from us_price_range import RANGE_NOTE

# Palette. Chosen for contrast on the white background email clients default to.
_HL = "#0b57d0"      # key fields (blue)
_POS = "#137333"     # favourable (green)
_NEG = "#c5221f"     # unfavourable (red)
_MUTED = "#5f6368"   # secondary fields (grey)
_TEXT = "#202124"    # primary text
_RULE = "#e8eaed"    # hairline separators

# Why every MACD divergence signal in the report is labelled reference only.
MACD_EVIDENCE = (
    "Reference only, not a buy or sell signal. Dates are the two price highs "
    "(bearish) or lows (bullish) the divergence is drawn between. Tested on "
    "the S&P 500, 2016-2026, replaying each day with only the data known then: "
    "bullish divergences (t +0.16), bearish divergences (t -2.00, but in only "
    "half the quarters, 0.7 percentile point), sell triggers (t -0.76) and buy "
    "triggers (t -0.47, the wrong way) -- none had an edge. A-share replays "
    "found the same."
)

# Why the skill flags sit on the muted line (2026-11-11).
SURGE_EVIDENCE = (
    "Surge near 60-day high (relative volume > 4, up > 5%, close above 80% of the 60-day high) is a weak "
    "reference: on the S&P 500, 2016-2026, flagged names did worse over 10 days only narrowly (t -1.94, "
    "63% of quarters), and a rule with no theory behind it needs far more than that to be believed. "
    "Forward review 2028-11."
)

# Matches the first percentage in a free-form string. Used only to pick a
# colour, so a leading-value match is sufficient even for ranges.
_LEADING_PERCENT_RE = re.compile(r"[+\-−–—]?\s*\d+(?:\.\d+)?\s*%")


def parse_signed_percent(text: str) -> float | None:
    """Extract the first signed percentage from *text*; None if there is none."""
    if not text:
        return None

    normalized = (
        str(text)
        .replace("−", "-")
        .replace("–", "-")
        .replace("＋", "+")
        .replace("％", "%")
    )

    match = _LEADING_PERCENT_RE.search(normalized)
    if not match:
        return None

    try:
        return float(match.group().replace(" ", "").rstrip("%"))
    except ValueError:
        return None


def signed_color(text: str, positive_is_good: bool = True) -> str:
    """Colour by sign; fall back to neutral rather than guessing."""
    value = parse_signed_percent(text)
    if value is None or value == 0:
        return _MUTED
    good = value > 0 if positive_is_good else value < 0
    return _POS if good else _NEG


def _kv(label: str, value: str, color: str, bold: bool = True) -> str:
    """Render one label/value pair: small grey label, prominent value."""
    weight = "700" if bold else "400"
    return (
        f'<span style="white-space:nowrap;margin-right:12px;">'
        f'<span style="color:{_MUTED};font-size:12px;">{html.escape(label)}</span>'
        f'<span style="color:{color};font-weight:{weight};font-size:15px;">'
        f"{html.escape(value)}</span>"
        f"</span>"
    )


def _section_title(text: str) -> str:
    return (
        f'<h3 style="font-size:15px;color:{_TEXT};font-weight:650;'
        f'margin:20px 0 8px;">{html.escape(text)}</h3>'
    )


def render_summary_html(summary: dict, generated_on: str) -> str:
    """Top-of-report counters: scanned / ok / failed / divergences / signals."""
    if not summary:
        return ""

    # The MACD counts stay grey even when non-zero: they are reference only
    # (MACD_EVIDENCE), and a green or red number reads as a call to act.
    cells = [
        ("Tickers", summary.get("total", 0), _HL),
        ("OK", summary.get("ok", 0), _MUTED),
        ("Failed", summary.get("failed", 0), _NEG if summary.get("failed") else _MUTED),
        ("Divergences (ref)", summary.get("with_divergence", 0), _MUTED),
        ("MACD buy (ref)", summary.get("buy_triggered", 0), _MUTED),
        ("MACD sell (ref)", summary.get("sell_triggered", 0), _MUTED),
    ]

    blocks = "".join(
        f'<td style="padding:0 14px 0 0;vertical-align:top;">'
        f'<div style="color:{_MUTED};font-size:11px;white-space:nowrap;">'
        f"{html.escape(label)}</div>"
        f'<div style="color:{color};font-size:20px;font-weight:700;'
        f'font-variant-numeric:tabular-nums;">{value}</div>'
        f"</td>"
        for label, value, color in cells
    )

    return (
        f'<div style="font-size:16px;font-weight:700;color:{_TEXT};">'
        f"US Stock MACD Analyzer</div>"
        f'<div style="color:{_MUTED};font-size:12px;margin-bottom:10px;">'
        f"{html.escape(generated_on)}</div>"
        f'<table cellpadding="0" cellspacing="0" role="presentation"'
        f' style="border-collapse:collapse;margin-bottom:4px;">'
        f"<tr>{blocks}</tr></table>"
    )



def render_market_trend_html(trend: dict | None) -> str:
    """Market trend panel, leading with the divergence conclusion.

    Divergences are the part of this panel worth seeing first: a bearish
    divergence on the weekly says the market may be topping, which matters far
    more than the "MACD above signal" state string that follows it.
    """
    if not trend:
        return ""

    entries = trend.get("indexes") or []
    if not entries:
        return (
            _section_title("Market Trend")
            + f'<div style="color:{_MUTED};font-size:13px;">'
            f"Index data unavailable; no market verdict this run.</div>"
        )

    verdict = str(trend.get("overall_verdict", ""))
    score = trend.get("overall_score")
    if "bullish" in verdict.lower():
        verdict_color = _POS
    elif "bearish" in verdict.lower():
        verdict_color = _NEG
    else:
        verdict_color = _MUTED

    score_txt = (
        f" (weighted score {score:+.2f}; weekly outweighs daily)"
        if isinstance(score, (int, float))
        else ""
    )

    head = (
        f'<div style="margin-bottom:10px;">'
        f'<span style="color:{_MUTED};font-size:12px;">Overall&nbsp;</span>'
        f'<span style="color:{verdict_color};font-size:18px;font-weight:700;">'
        f"{html.escape(verdict)}</span>"
        f'<span style="color:{_MUTED};font-size:11px;">'
        f"{html.escape(score_txt)}</span></div>"
    )

    bearish, bullish = collect_divergent_indexes(trend)

    banner = ""
    for icon, label, names, color in (
        ("!", "Bearish divergence", bearish, _NEG),
        ("*", "Bullish divergence", bullish, _POS),
    ):
        if not names:
            continue
        banner += (
            f'<div style="border-left:3px solid {color};padding:6px 0 6px 10px;'
            f'margin-bottom:6px;">'
            f'<span style="color:{color};font-weight:700;font-size:14px;">'
            f"{icon} {label}</span>"
            f'<span style="color:{_TEXT};font-size:13px;">&nbsp;'
            f'{html.escape(", ".join(names))}</span></div>'
        )

    if not banner:
        banner = (
            f'<div style="color:{_MUTED};font-size:12px;margin-bottom:6px;">'
            f"No divergences on daily or weekly.</div>"
        )

    rows = ""
    for entry in entries:
        daily = entry.get("daily")
        weekly = entry.get("weekly")

        price = ""
        if daily:
            price = f"close {daily['close']:.2f}"
            pct = daily.get("pct_change")
            if pct is not None and not (isinstance(pct, float) and math.isnan(pct)):
                price += f" ({pct:+.2f}%)"

        tf_lines = ""
        for tf_name, tf in (("Weekly", weekly), ("Daily", daily)):
            if tf:
                note = " (week in progress)" if tf.get("period_incomplete") else ""
                text = f"{tf_name}{note}: {timeframe_phrase(tf)}"
            else:
                text = f"{tf_name}: insufficient data"
            tf_lines += (
                f'<div style="color:{_MUTED};font-size:11.5px;'
                f'line-height:1.7;">{html.escape(text)}</div>'
            )

        rows += (
            f'<div style="padding:8px 0;border-top:1px solid {_RULE};">'
            f'<div style="font-size:13px;color:{_TEXT};font-weight:600;">'
            f'{html.escape(entry["name"])}'
            f'<span style="color:{_MUTED};font-weight:400;">&nbsp;'
            f'{html.escape(entry.get("verdict", ""))}&nbsp;&nbsp;'
            f"{html.escape(price)}</span></div>"
            f"{tf_lines}</div>"
        )

    return _section_title("Market Trend (MACD daily + weekly)") + head + banner + rows


def render_divergence_list_html(items: list[dict]) -> str:
    """Tickers with divergences, labelled reference only (see MACD_EVIDENCE)."""
    footer = (
        f'<div style="color:{_MUTED};font-size:11.5px;line-height:1.6;margin-top:6px;">'
        f"{html.escape(MACD_EVIDENCE)}</div>"
    )
    if not items:
        return (
            _section_title("Tickers With Divergences (reference only)")
            + f'<div style="color:{_MUTED};font-size:13px;">'
            f"No divergences found today.</div>"
            + footer
        )

    rows = "".join(
        f'<div style="padding:7px 0;border-top:1px solid {_RULE};">'
        f'<span style="color:{_HL};font-weight:700;font-size:14px;">'
        f'{html.escape(item["ticker"])}</span>'
        f'<span style="color:{_TEXT};font-size:14px;">&nbsp;'
        f'{html.escape(item.get("name", ""))}</span>'
        f'<div style="color:{_MUTED};font-size:12px;line-height:1.7;">'
        f'{html.escape(", ".join(item.get("divergences") or []))}</div>'
        f"</div>"
        for item in items
    )

    return (
        _section_title(f"Tickers With Divergences ({len(items)}, reference only)")
        + rows
        + footer
    )


def render_insider_buys_html(insider: dict | None) -> str:
    """S&P 500 companies with recent open-market insider buys: a weak reference, never scored.

    A failed fetch says so: an empty list would read as "nobody bought".
    """
    if not insider:
        return ""
    from us_insider import EVIDENCE, MAX_ROWS, format_value

    title = _section_title("Recent Insider Buying (weak reference)")
    footer = (
        f'<div style="color:{_MUTED};font-size:11.5px;line-height:1.6;margin-top:6px;">'
        f"{html.escape(EVIDENCE)}</div>"
    )
    status = insider.get("status")
    items = insider.get("items") or []
    window = insider.get("window") or ["?", "?"]
    if status == "no_agent":
        note = "Not fetched: SEC_USER_AGENT is not set."
    elif status == "failed":
        note = (f"Unavailable today ({insider.get('error', 'unknown error')}). "
                "This is not the same as no buying.")
    elif not items:
        note = f"No open-market buys by S&P 500 insiders, Form 4 filed {window[0]} ~ {window[1]}."
    else:
        note = None
    if note:
        return title + f'<div style="color:{_MUTED};font-size:13px;">{html.escape(note)}</div>' + footer

    rows = "".join(
        f'<div style="padding:7px 0;border-top:1px solid {_RULE};">'
        f'<span style="color:{_HL};font-weight:700;font-size:14px;">{html.escape(row["ticker"])}</span>'
        f'<span style="color:{_TEXT};font-size:14px;">&nbsp;{html.escape(row["name"])}</span>'
        f'<span style="color:{_POS};font-weight:700;font-size:14px;">&nbsp;&nbsp;{format_value(row["value"])}</span>'
        f'<div style="color:{_MUTED};font-size:12px;line-height:1.7;">'
        f'{html.escape(", ".join(row["roles"]))} | {row["filings"]} filing(s), last '
        f'{row["last_filed"][:4]}-{row["last_filed"][4:6]}-{row["last_filed"][6:]}</div>'
        f"</div>"
        for row in items[:MAX_ROWS]
    )
    more = len(items) - MAX_ROWS
    if more > 0:
        rows += f'<div style="color:{_MUTED};font-size:12px;padding-top:4px;">... and {more} more</div>'
    head = (
        f'<div style="color:{_MUTED};font-size:12px;margin-bottom:4px;">'
        f"Form 4 filed {window[0]} ~ {window[1]} (last 10 EDGAR days), largest first.</div>"
    )
    return _section_title(f"Recent Insider Buying ({len(items)}, weak reference)") + head + rows + footer


def render_ml_avoid_html(info: dict | None) -> str:
    """The ML bottom 10 small/mid caps with market data: a weak reference, never scored."""
    if not info:
        return ""
    from us_ml_avoid import describe_avoid, flag_note

    footer = (
        f'<div style="color:{_MUTED};font-size:11.5px;line-height:1.6;margin-top:6px;">'
        f"{html.escape(info.get('evidence', ''))}</div>"
        if info.get("evidence") else ""
    )
    rows = "".join(
        f'<div style="padding:7px 0;border-top:1px solid {_RULE};">'
        f'<div style="color:{_TEXT};font-size:13.5px;font-weight:700;">{html.escape(r["head"])}</div>'
        f'<div style="color:{_MUTED};font-size:12px;line-height:1.6;">{html.escape(r["size"])}</div>'
        f'<div style="color:{_MUTED};font-size:12px;line-height:1.6;">{html.escape(r["context"])}</div>'
        + (f'<div style="color:{_NEG};font-size:12px;font-weight:700;">! {html.escape(", ".join(r["flags"]))}</div>'
           if r["flags"] else "")
        + "</div>"
        for r in info.get("rows") or []
    )
    note = (
        f'<div style="color:{_MUTED};font-size:11.5px;line-height:1.6;margin-top:6px;">'
        f"{html.escape(flag_note())}</div>"
        if info.get("rows") else ""
    )
    return (
        _section_title("Small/Mid-Cap ML Bottom 10 (weak reference)")
        + f'<div style="color:{_MUTED};font-size:13px;line-height:1.6;margin-bottom:4px;">'
        f"{html.escape(describe_avoid(info))}</div>"
        + rows
        + note
        + footer
    )


def render_ticker_row_html(row: dict) -> str:
    """Render one ticker as two lines: key fields bold, details demoted below."""
    head = (
        f'<div style="font-size:16px;font-weight:700;color:{_TEXT};'
        f'margin-bottom:4px;">'
        f'<span style="color:{_HL};">{html.escape(row["ticker"])}</span>'
        f'&nbsp;{html.escape(row.get("name", ""))}'
        f"</div>"
    )

    # These decide whether the name is worth a look today. The MACD signal is
    # not among them: it is reference only (MACD_EVIDENCE) and sits below.
    key_parts = []

    # The composite score and its buy labels are gone: no measurable edge on
    # US large caps (scripts/skill_eval.py). The skill flags are on the muted
    # line below since 2026-11-11 (SURGE_EVIDENCE).
    if row.get("market_corr"):
        key_parts.append(
            _kv("Excess ", row["market_corr"], signed_color(row["market_corr"]))
        )

    key_line = (
        f'<div style="margin-bottom:5px;line-height:1.9;">'
        f'{"".join(key_parts)}</div>'
        if key_parts
        else ""
    )

    # Patterns get their own line: a broken-out pattern is an event, and
    # burying it in the detail run-on would hide it.
    pattern_line = ""
    if row.get("patterns"):
        pattern_line = (
            f'<div style="color:{_HL};font-size:12.5px;line-height:1.7;'
            f'margin-bottom:3px;">'
            f'Patterns: {html.escape(", ".join(row["patterns"]))}</div>'
        )

    # Everything else: kept in full, but small enough not to compete. No ML
    # here: the model has no edge on these large caps (removed 2026-10-06).
    rest = []
    # Today's close and the all-time range (adjusted to today's terms, us_price_range.py) lead the line.
    if row.get("danger"):
        rest.append(f'Weak ref: {row["danger"]}')
    if row.get("close") is not None:
        rest.append(f'Close {row["close"]:,.2f}')
    if row.get("all_time"):
        rest.append(row["all_time"])
    # The weekly confluence only qualifies the MACD signal (a continuation or a
    # counter-trend bounce), so it goes wherever the signal goes.
    macd = f'MACD (reference only): {row.get("signal", "-")}'
    if row.get("summary") and row["summary"] != "-":
        macd += f' ({row["summary"]})'
    confluence = row.get("confluence")
    if confluence == "confirmed":
        macd += ", weekly confirms"
    elif confluence == "conflicting":
        macd += ", weekly conflicts"
    rest.append(macd)
    if row.get("weekly_phrase"):
        rest.append(f'Weekly: {row["weekly_phrase"]}')
    if row.get("relative_volume") is not None:
        rest.append(f'RelVol: {row["relative_volume"]}')
    if row.get("skills_active"):
        rest.append(f'Skills: {row["skills_active"]}')
    if row.get("earnings_warning"):
        rest.append("! earnings within window")

    detail_line = (
        f'<div style="color:{_MUTED};font-size:12px;line-height:1.7;">'
        f'{html.escape(" | ".join(rest))}</div>'
    )

    return (
        f'<div style="padding:10px 0;border-bottom:1px solid {_RULE};">'
        f"{head}{key_line}{pattern_line}{detail_line}</div>"
    )


def render_email_html(
    body_lines: list[str],
    ticker_rows: list[dict],
    summary: dict | None = None,
    market_trend: dict | None = None,
    divergence_items: list[dict] | None = None,
    generated_on: str = "",
    attachments: list[str] | None = None,
    insider: dict | None = None,
    ml_avoid: dict | None = None,
) -> str:
    """Assemble the full HTML email.

    The three leading panels (summary / market trend / divergences) are laid
    out for phone reading. The remaining plain-text content is preserved as-is
    inside a <pre>: those are prose paragraphs, and re-flowing them into HTML
    blocks makes them harder to read, not easier.
    """
    plain_tail = html.escape("\n".join(body_lines))

    rows_html = "".join(render_ticker_row_html(r) for r in ticker_rows)
    if rows_html:
        rows_html = (
            f'<h3 style="font-size:15px;color:{_TEXT};margin:18px 0 4px;">'
            f"Per-Ticker Detail</h3>"
            f'<div style="color:{_MUTED};font-size:12px;margin-bottom:8px;">'
            f"In watchlist order. Bold fields are the decision drivers; "
            f"the rest, including the reference-only MACD signal, is on each "
            f"ticker's second line. {html.escape(SURGE_EVIDENCE)} {html.escape(RANGE_NOTE)}</div>"
            f"{rows_html}"
        )

    attachment_html = ""
    if attachments:
        items = "".join(f"<li>{html.escape(name)}</li>" for name in attachments)
        attachment_html = (
            f'<div style="margin-top:16px;color:{_MUTED};font-size:12px;">'
            f"<strong>Attached charts:</strong>"
            f'<ul style="margin:4px 0 0 18px;padding:0;">{items}</ul></div>'
        )

    head_html = (
        render_summary_html(summary or {}, generated_on)
        + render_market_trend_html(market_trend)
        + render_divergence_list_html(divergence_items or [])
        + render_insider_buys_html(insider)
        + render_ml_avoid_html(ml_avoid)
    )

    return (
        '<div style="font-family:-apple-system,BlinkMacSystemFont,'
        "'Segoe UI',Roboto,sans-serif;max-width:100%;padding:8px;\">"
        f"{head_html}"
        f"{rows_html}"
        f"{attachment_html}"
        f'<pre style="white-space:pre-wrap;word-wrap:break-word;'
        f"font-size:12px;color:#3c4043;font-family:ui-monospace,"
        f'SFMono-Regular,Menlo,monospace;margin-top:20px;">{plain_tail}</pre>'
        "</div>"
    )
