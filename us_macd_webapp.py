"""
us_macd_webapp.py — Pure-Python HTTP Server and Scheduler Module

Responsibilities:
  - Serve a REST API via http.server.ThreadingHTTPServer (no external web framework)
  - Handle POST /api/analyze: run the full analysis pipeline, return JSON results
  - Handle GET /api/default-tickers: return contents of tickers.txt as JSON
  - Handle GET /api/health: return status and current US market session state
  - Serve static frontend files from the webapp/ subdirectory
  - Serve generated chart images from web_runs/ under the /runs/ URL path
  - Run a scheduler daemon thread for daily analysis and email reporting
  - Send HTML email reports via SMTP with optional chart attachment
  - Support --run-report-now CLI flag for GitHub Actions invocation

REST API endpoints:
  POST /api/analyze          Run analysis pipeline, return JSON results
  GET  /api/default-tickers  Return tickers.txt content as JSON string
  GET  /api/health           Return {"status": "ok", "market_status": ...}
  GET  /runs/{run_id}/{file} Serve chart images
  GET  /*                    Serve static files from webapp/

Environment variables (see design.md for full table):
  PORT, SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, REPORT_EMAIL_TO,
  DAILY_SCHEDULE_ENABLED, DAILY_SCHEDULE_TIME, DAILY_SCHEDULE_TIMEZONE,
  DAILY_SCHEDULE_RUN_ON_START, EARNINGS_WINDOW_DAYS, MACD_DIVERGENCE_SOURCE,
  MPLCONFIGDIR

All UI text, labels, and error messages are English/ASCII only — no CJK characters.
"""

from __future__ import annotations

import json
import mimetypes
import os
import smtplib
import threading
import logging
import urllib.parse
import tempfile
import uuid
from datetime import datetime, date, time as datetime_time, timedelta
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    from backports.zoneinfo import ZoneInfo

from us_macd_analyzer import SmtpConfig, fetch_data, parse_ticker_file, run_analysis

# After us_macd_analyzer, which sets MPLCONFIGDIR: matplotlib reads it once, on first import.
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from us_email_render import MACD_EVIDENCE, render_email_html
from us_insider import format_insider_lines, recent_insider_buys
from us_ml_avoid import attach_market_data, format_avoid_lines, load_avoid
from us_price_range import RANGE_NOTE, all_time_range, format_range
from us_market_correlation import (
    BENCHMARK_TICKER,
    compute_market_correlation,
    format_market_correlation,
    format_market_exposure_lines,
    summarize_market_correlation,
)
from us_macd_weekly import (
    WEEKLY_HISTORY_DAYS,
    analyze_weekly,
    compute_confluence,
    format_weekly_lines,
    summarize_confluence,
    weekly_phrase,
)
from us_market_trend import analyze_market_trend, format_market_trend_lines
from pattern_recognition import detect_all_patterns
from us_signal_funnel import (
    NON_TRIGGER_TYPES,
    build_signal_funnel,
    filter_fresh_signals,
    format_signal_funnel_lines,
)

logger = logging.getLogger(__name__)

WEBAPP_DIR = os.path.join(os.path.dirname(__file__), "webapp")
RUNS_DIR = os.path.join(os.path.dirname(__file__), "web_runs")
TICKERS_PATH = os.path.join(os.path.dirname(__file__), "tickers.txt")

# Upper bound on /api/analyze's period, in trading days (about 20 years).
MAX_PERIOD = 5000


def _new_run_id() -> str:
    """Timestamp plus a random suffix: two runs in the same second must not share a directory."""
    return f"{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"


def _analysis_param_error(period: int, lookback: int, fast: int, slow: int, signal_period: int) -> str | None:
    """Why these MACD parameters cannot produce a result, or None when they can."""
    if fast < 1 or signal_period < 1:
        return "fast and signal must be at least 1"
    if slow <= fast:
        return "slow must be greater than fast"
    if period < slow + signal_period or period > MAX_PERIOD:
        return f"period must be between slow + signal ({slow + signal_period}) and {MAX_PERIOD}"
    if not 1 <= lookback <= period:
        return "lookback must be between 1 and period"
    return None


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first_day = date(year, month, 1)
    first_weekday = first_day.weekday()
    offset = (weekday - first_weekday + 7) % 7
    return first_day.replace(day=1 + offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last_day = date(year, 12, 31)
    else:
        last_day = date(year, month + 1, 1) - timedelta(days=1)
    while last_day.weekday() != weekday:
        last_day = last_day - timedelta(days=1)
    return last_day


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_fixed_holiday(year: int, month: int, day: int) -> date:
    holiday = date(year, month, day)
    if holiday.weekday() == 5:
        if month == 1 and day == 1:
            return date(year - 1, 12, 31)
        return holiday - timedelta(days=1)
    if holiday.weekday() == 6:
        return holiday + timedelta(days=1)
    return holiday


def is_us_market_holiday(d: date) -> bool:
    """Return True if date is a US federal market holiday."""
    year = d.year

    holidays = {
        _observed_fixed_holiday(year, 1, 1),   # New Year's Day
        _nth_weekday(year, 1, 0, 3),            # MLK Day, 3rd Monday in January
        _nth_weekday(year, 2, 0, 3),            # Presidents' Day, 3rd Monday in February
        _easter_sunday(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),              # Memorial Day, last Monday in May
        _observed_fixed_holiday(year, 6, 19),  # Juneteenth
        _observed_fixed_holiday(year, 7, 4),   # Independence Day
        _nth_weekday(year, 9, 0, 1),            # Labor Day, 1st Monday in September
        _nth_weekday(year, 11, 3, 4),           # Thanksgiving, 4th Thursday in November
        _observed_fixed_holiday(year, 12, 25),  # Christmas
    }

    return d in holidays


def get_market_status(now: datetime | None = None) -> str:
    """Return one of: regular_session, pre_market, after_hours, market_closed."""
    tz = ZoneInfo("America/New_York")
    now = now or datetime.now(tz)
    if now.tzinfo is None:
        now = now.replace(tzinfo=tz)
    else:
        now = now.astimezone(tz)

    if now.weekday() >= 5:
        return "market_closed"
    if is_us_market_holiday(now.date()):
        return "market_closed"

    current_time = now.time()
    if datetime_time(9, 30) <= current_time < datetime_time(16, 0):
        return "regular_session"
    if datetime_time(4, 0) <= current_time < datetime_time(9, 30):
        return "pre_market"
    if datetime_time(16, 0) <= current_time < datetime_time(20, 0):
        return "after_hours"
    return "market_closed"


def _inside(base_dir: str, candidate: str) -> bool:
    """True when *candidate* is *base_dir* itself or lies below it.

    A plain ``startswith`` on the absolute path also accepts a sibling whose
    name merely begins with the base directory's (``web_runs_x`` next to
    ``web_runs``), which ``/runs/../web_runs_x/...`` reaches.
    """
    base_dir = os.path.abspath(base_dir)
    candidate = os.path.abspath(candidate)
    try:
        return os.path.commonpath([base_dir, candidate]) == base_dir
    except ValueError:  # different drives on Windows
        return False


class RequestHandler(BaseHTTPRequestHandler):
    ROUTES = {
        "GET /api/health": "handle_health",
        "GET /api/default-tickers": "handle_default_tickers",
        "POST /api/analyze": "handle_analyze",
    }

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/runs/"):
            self._serve_run_file(path)
            return

        route = f"GET {path}"
        handler_name = self.ROUTES.get(route)
        if handler_name:
            getattr(self, handler_name)()
        else:
            self._serve_static(path)

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        route = f"POST {path}"
        handler_name = self.ROUTES.get(route)
        if handler_name:
            getattr(self, handler_name)()
        else:
            self._send_json({"error": "Not found"}, status=404)

    def handle_health(self) -> None:
        self._send_json({"status": "ok", "market_status": get_market_status()})

    def handle_default_tickers(self) -> None:
        try:
            with open(TICKERS_PATH, "r", encoding="utf-8") as handle:
                payload = handle.read()
        except OSError as exc:
            logger.warning("handle_default_tickers: failed to read tickers file: %s", exc)
            self._send_json({"error": "Unable to read tickers file"}, status=500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def handle_analyze(self) -> None:
        body = self._read_json()
        if body is None:
            return

        codes_text = body.get("codes_text")
        if not isinstance(codes_text, str) or not codes_text.strip():
            self._send_json({"error": "codes_text is required"}, status=400)
            return

        tickers = parse_ticker_file(codes_text)
        if not tickers:
            self._send_json({"error": "No valid tickers found"}, status=400)
            return

        try:
            period = int(body.get("period", 300))
            lookback = int(body.get("lookback", 60))
            order = str(body.get("order", "desc"))
            fast = int(body.get("fast", 12))
            slow = int(body.get("slow", 26))
            signal_period = int(body.get("signal", 9))
        except (TypeError, ValueError):
            self._send_json({"error": "Invalid numeric parameters"}, status=400)
            return

        problem = _analysis_param_error(period, lookback, fast, slow, signal_period)
        if problem:
            self._send_json({"error": problem}, status=400)
            return

        run_id = _new_run_id()
        output_dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(output_dir, exist_ok=True)

        try:
            results = run_analysis(
                tickers,
                output_dir=output_dir,
                period=period,
                lookback=lookback,
                order=order,
                fast=fast,
                slow=slow,
                signal_period=signal_period,
            )
        except Exception as exc:
            logger.exception("handle_analyze: run_analysis failed")
            self._send_json({"error": "Analysis pipeline failed"}, status=500)
            return

        chart_url = None
        if results and results[0].get("chart_url"):
            chart_url = f"/runs/{run_id}/{os.path.basename(results[0]['chart_url'])}"

        summary = {
            "ticker_count": len(results),
            "bullish_divergence_count": sum(1 for item in results if item.get("has_bullish_divergence")),
            "bearish_divergence_count": sum(1 for item in results if item.get("has_bearish_divergence")),
        }
        triggered_buy_signals = [
            {"ticker": item["ticker"], **item["buy_signal"]}
            for item in results
            if item.get("buy_signal")
        ]
        triggered_sell_signals = []
        for item in results:
            for signal in item.get("sell_signals", []):
                triggered_sell_signals.append({"ticker": item["ticker"], **signal})

        self._send_json(
            {
                "run_id": run_id,
                "chart_url": chart_url,
                "summary": summary,
                "results": results,
                "triggered_buy_signals": triggered_buy_signals,
                "triggered_sell_signals": triggered_sell_signals,
            }
        )

    def _serve_run_file(self, path: str) -> None:
        relative_path = path[len("/runs/"):].lstrip("/")
        file_path = os.path.normpath(os.path.join(RUNS_DIR, relative_path))
        if not _inside(RUNS_DIR, file_path) or not os.path.isfile(file_path):
            self._send_json({"error": "Not found"}, status=404)
            return
        self._send_static_file(file_path)

    def _serve_static(self, path: str) -> None:
        if not path or path == "/":
            path = "/index.html"
        static_path = os.path.normpath(os.path.join(WEBAPP_DIR, path.lstrip("/")))
        if not _inside(WEBAPP_DIR, static_path) or not os.path.isfile(static_path):
            self._send_json({"error": "Not found"}, status=404)
            return
        self._send_static_file(static_path)

    def _send_static_file(self, file_path: str) -> None:
        content_type, _ = mimetypes.guess_type(file_path)
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.end_headers()
        with open(file_path, "rb") as handle:
            self.wfile.write(handle.read())

    def _read_json(self) -> dict | None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0
        body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return None
        # A list, string or null is valid JSON too; the handlers index the
        # body as a dict, and without this an AttributeError dropped the
        # connection with no response at all.
        if not isinstance(payload, dict):
            self._send_json({"error": "JSON body must be an object"}, status=400)
            return None
        return payload

    def _send_json(self, payload: object, status: int = 200) -> None:
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def _split_recipients(recipients: str) -> list[str]:
    return [recipient.strip() for recipient in recipients.split(",") if recipient.strip()]


def _has_prerequisites(signal_obj: dict | None) -> bool:
    """The setup is live: prerequisites met, whether or not a trigger has fired yet."""
    if not signal_obj:
        return False
    if signal_obj.get("trigger_type") == "prereq_failed":
        return False
    return signal_obj.get("prerequisites_met") is not False


def _is_triggered(signal_obj: dict | None) -> bool:
    """A trigger actually fired.

    ``pending`` is a live setup, not a signal. Counting it (as this did until
    2026-11-15) put "1 MACD signal(s)" in the subject and the header counts,
    and attached the chart, while the funnel in the same email said
    "pending 1 | triggered 0".
    """
    return _has_prerequisites(signal_obj) and signal_obj.get("trigger_type") not in NON_TRIGGER_TYPES


def _build_pdf_report(chart_paths: list[str], output_pdf_path: str) -> str:
    if not chart_paths:
        raise ValueError("No chart paths provided for PDF generation.")

    with PdfPages(output_pdf_path) as pdf:
        for chart_path in chart_paths:
            if not chart_path or not os.path.isfile(chart_path):
                continue
            image = mpimg.imread(chart_path)
            # A Figure built directly, not plt.figure(): see generate_chart.
            fig = Figure(figsize=(11.0, 8.5))
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.imshow(image)
            fig.tight_layout(pad=0)
            pdf.savefig(fig, bbox_inches="tight")

    return output_pdf_path


def _is_env_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_schedule_time(schedule_time: str) -> tuple[int, int]:
    if not isinstance(schedule_time, str):
        raise ValueError("DAILY_SCHEDULE_TIME must be a string in HH:MM format")

    parts = schedule_time.strip().split(":")
    if len(parts) != 2:
        raise ValueError("DAILY_SCHEDULE_TIME must be in HH:MM format")

    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError as exc:
        raise ValueError("DAILY_SCHEDULE_TIME must contain valid integers") from exc

    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError("DAILY_SCHEDULE_TIME must be a valid time between 00:00 and 23:59")

    return hour, minute


def _next_run_datetime(schedule_time: str, tz: ZoneInfo) -> datetime:
    hour, minute = _parse_schedule_time(schedule_time)
    now = datetime.now(tz)
    next_run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(days=1)
    return next_run


def _load_default_tickers() -> list[tuple[str, str]]:
    try:
        with open(TICKERS_PATH, "r", encoding="utf-8") as handle:
            return parse_ticker_file(handle.read())
    except OSError as exc:
        raise RuntimeError("Unable to read default tickers file") from exc


def load_smtp_config_from_env() -> SmtpConfig:
    smtp_host = (os.getenv("SMTP_HOST") or "smtp.gmail.com").strip()

    # An empty-but-present variable is a real value, so getenv's default does
    # not apply to it and int("") raises. Treat blank as unset.
    smtp_port_raw = (os.getenv("SMTP_PORT") or "").strip()
    smtp_port = int(smtp_port_raw) if smtp_port_raw else 587

    smtp_user = (os.getenv("SMTP_USER") or "").strip()

    # Google presents App Passwords as "abcd efgh ijkl mnop". Pasting that
    # verbatim is the single most common cause of a 535: the spaces are part
    # of the display format, not the credential. Strip all internal whitespace
    # rather than just the ends.
    smtp_password = "".join((os.getenv("SMTP_PASSWORD") or "").split())

    recipients = _split_recipients(os.getenv("REPORT_EMAIL_TO", ""))

    if not smtp_user or not smtp_password:
        raise ValueError("SMTP_USER and SMTP_PASSWORD must be configured before sending email.")

    if not recipients:
        raise ValueError("REPORT_EMAIL_TO must be configured with at least one recipient.")

    return SmtpConfig(
        host=smtp_host,
        port=smtp_port,
        user=smtp_user,
        password=smtp_password,
        recipients=recipients,
    )


def _summarize_result_for_email(result: dict) -> tuple[str, str]:
    signal = result.get("signal")
    summary = result.get("summary")
    if signal is not None or summary is not None:
        return signal or "-", summary or "-"

    buy_signal = result.get("buy_signal")
    sell_signals = result.get("sell_signals", []) or []

    if _has_prerequisites(buy_signal):
        trigger_type = buy_signal.get("trigger_type", "buy")
        return (
            "buy" if trigger_type != "pending" else "pending",
            "Awaiting trigger" if trigger_type == "pending" else trigger_type,
        )

    valid_sell_signals = [s for s in sell_signals if _has_prerequisites(s)]
    if valid_sell_signals:
        return (
            "sell",
            ", ".join(
                s.get("trigger_type", "Sell signal") for s in valid_sell_signals
            ),
        )

    if result.get("has_bullish_divergence"):
        return "-", "Bullish divergence"
    if result.get("has_bearish_divergence"):
        return "-", "Bearish divergence"

    return "-", "-"


def build_report_summary(results: list[dict]) -> dict:
    """Aggregate counters shown at the top of the report."""
    return {
        "total": len({result.get("ticker") for result in results}),
        "ok": sum(1 for result in results if not result.get("error")),
        "failed": sum(1 for result in results if result.get("error")),
        "with_divergence": sum(
            1
            for result in results
            if result.get("has_bullish_divergence") or result.get("has_bearish_divergence")
        ),
        "buy_triggered": sum(
            1 for result in results if _is_triggered(result.get("buy_signal"))
        ),
        "sell_triggered": sum(
            1
            for result in results
            for s in (result.get("sell_signals", []) or [])
            if _is_triggered(s)
        ),
    }


def _divergence_labels(result: dict) -> list[str]:
    """E.g. "bearish divergence (2026-08-20 ~ 2026-09-25)": the two price extremes."""
    spans = result.get("divergence_spans") or {}
    labels = []
    for kind in ("bullish", "bearish"):
        if result.get(f"has_{kind}_divergence"):
            span = spans.get(kind)
            labels.append(f"{kind} divergence ({span[0]} ~ {span[1]})" if span else f"{kind} divergence")
    return labels


def build_divergence_items(results: list[dict]) -> list[dict]:
    """Tickers carrying at least one divergence, for the dedicated panel."""
    return [
        {
            "ticker": result.get("ticker", "-"),
            "name": result.get("name", ""),
            "divergences": _divergence_labels(result),
        }
        for result in results
        if not result.get("error") and _divergence_labels(result)
    ]


def build_ticker_rows(results: list[dict]) -> list[dict]:
    """Flatten results into the row dicts the HTML renderer expects."""
    rows: list[dict] = []
    for result in results:
        if result.get("error"):
            continue

        signal, summary = _summarize_result_for_email(result)
        skills = result.get("skills") or {}

        active = [
            name
            for key, name in (
                ("skill_1", "pullback"),
                ("skill_2", "low-zone"),
                ("skill_3", "RV risk"),
                ("skill_4", "surge risk"),
                ("skill_5", "consolidation"),
                ("skill_6", "trend"),
            )
            if skills.get(key)
        ]

        rel_vol = skills.get("relative_volume")

        rows.append(
            {
                "ticker": result.get("ticker", "-"),
                "name": result.get("name", ""),
                "close": result.get("last_close"),
                "all_time": format_range(result.get("all_time")) or None,
                "signal": signal,
                "summary": summary,
                "danger": skills.get("danger"),
                "relative_volume": (
                    f"{rel_vol:.2f}" if isinstance(rel_vol, (int, float)) else None
                ),
                "skills_active": ", ".join(active) if active else None,
                "market_corr": format_market_correlation(result.get("market_corr"))
                if result.get("market_corr")
                else None,
                "earnings_warning": bool(result.get("earnings_warning")),
                "confluence": (result.get("confluence") or {}).get("strength"),
                "confluence_note": (result.get("confluence") or {}).get("note"),
                "weekly_phrase": weekly_phrase(result["weekly"])
                if result.get("weekly")
                else None,
                "patterns": [
                    f"{p['name']} ({p['confidence']:.2f}"
                    f"{', broken out' if p['breakout'] else ''})"
                    for p in (result.get("patterns") or [])
                ],
            }
        )

    return rows


def format_pattern_lines(results: list[dict]) -> list[str]:
    """Plain-text section listing detected chart patterns.

    Only tickers with at least one pattern appear. Patterns that have already
    broken out are marked, since an unconfirmed pattern is a hypothesis and a
    broken-out one is an event.
    """
    with_patterns = [
        result
        for result in results
        if not result.get("error") and result.get("patterns")
    ]
    if not with_patterns:
        return []

    total = sum(len(r["patterns"]) for r in with_patterns)
    lines = [f"=== Chart Patterns ({total} across {len(with_patterns)} tickers) ==="]

    for result in with_patterns:
        lines.append(f"  {result.get('ticker', '-')} {result.get('name', '')}")
        for pattern in result["patterns"]:
            marker = " [broken out]" if pattern["breakout"] else " [forming]"
            detail = f"      {pattern['name']} conf {pattern['confidence']:.2f}{marker}"
            if pattern.get("notes"):
                detail += f" -- {pattern['notes']}"
            lines.append(detail)

    lines.append("")
    return lines


def build_email_body_lines(
    results: list[dict],
    run_id: str,
    summary: dict,
    market_trend: dict | None = None,
    funnel: dict | None = None,
    exposure: dict | None = None,
    insider: dict | None = None,
    ml_avoid: dict | None = None,
) -> list[str]:
    """Plain-text report body. Mirrors the HTML version's content exactly."""
    lines = [
        f"US Stock MACD Analyzer Report - {datetime.now().strftime('%Y-%m-%d')}",
        f"Run ID: {run_id}",
        f"Tickers: {summary['total']} | OK: {summary['ok']} | Failed: {summary['failed']}",
        f"Divergences: {summary['with_divergence']}"
        f" | MACD buy: {summary['buy_triggered']}"
        f" | MACD sell: {summary['sell_triggered']} (MACD: reference only)",
    ]
    lines.append("")

    if market_trend:
        lines.extend(format_market_trend_lines(market_trend))

    divergence_items = build_divergence_items(results)
    if divergence_items:
        lines.append("=== Tickers With Divergences (reference only) ===")
        for item in divergence_items:
            lines.append(
                f"  {item['ticker']} {item['name']}: "
                f"{', '.join(item['divergences'])}"
            )
        lines.append(f"  {MACD_EVIDENCE}")
        lines.append("")

    # Market-wide, so it sits with the other head panels rather than per ticker.
    lines.extend(format_insider_lines(insider))
    lines.extend(format_avoid_lines(ml_avoid))

    # Weekly context sits above the per-ticker detail: whether a daily signal
    # agrees with its weekly trend changes how the detail below should be read.
    lines.extend(format_weekly_lines(results))

    pattern_lines = format_pattern_lines(results)
    if pattern_lines:
        lines.extend(pattern_lines)

    if exposure:
        lines.extend(format_market_exposure_lines(exposure))

    lines.append("=== Per-Ticker Detail ===")
    lines.append(f"  {RANGE_NOTE}")
    for row in build_ticker_rows(results):
        detail = f"  {row['ticker']} {row['name']}"
        if row.get("close") is not None:
            detail += f" | close {row['close']:,.2f}"
        if row.get("all_time"):
            detail += f" | {row['all_time']}"
        detail += f" | MACD (ref): {row['signal']}"
        if row.get("danger"):
            detail += f" | {row['danger']}"
        if row.get("skills_active"):
            detail += f" | skills: {row['skills_active']}"
        if row.get("market_corr"):
            detail += f" | excess: {row['market_corr']}"
        if row.get("relative_volume") is not None:
            detail += f" | relvol: {row['relative_volume']}"
        if row.get("earnings_warning"):
            detail += " | ! earnings"
        lines.append(detail)
    lines.append("")

    failed = [r for r in results if r.get("error")]
    if failed:
        lines.append("=== Failed ===")
        for result in failed:
            lines.append(f"  {result.get('ticker', '-')}: {result.get('error')}")
        lines.append("")

    # The funnel prints whether or not signals fired: with signals it confirms
    # the pipeline, without them it explains the absence.
    if funnel:
        funnel_lines = format_signal_funnel_lines(funnel)
        if funnel_lines:
            lines.extend(funnel_lines)
            lines.append("")

    return lines


def attachment_names(chart_paths: list[str] | None, run_id: str) -> list[str]:
    """Names of the files actually attached, matching send_email_report's logic.

    Several charts are merged into a single PDF, so listing the source PNG
    names would name files the recipient never receives.
    """
    paths = [path for path in (chart_paths or []) if path]
    if len(paths) > 1:
        return [f"macd-report-{run_id}.pdf"]
    return [os.path.basename(path) for path in paths]


def _build_email_body(
    results: list[dict],
    run_id: str,
    chart_paths: list[str] | None = None,
    market_trend: dict | None = None,
    funnel: dict | None = None,
    insider: dict | None = None,
    ml_avoid: dict | None = None,
    *,
    summary: dict | None = None,
    body_lines: list[str] | None = None,
) -> str:
    """Render the HTML email body for *results*.

    *summary* and *body_lines* are computed here when not passed;
    send_email_report passes the ones it already built for the plain-text part.
    """
    if summary is None:
        summary = build_report_summary(results)
    if body_lines is None:
        body_lines = build_email_body_lines(
            results,
            run_id,
            summary,
            market_trend=market_trend,
            funnel=funnel,
            exposure=summarize_market_correlation(results),
            insider=insider,
            ml_avoid=ml_avoid,
        )

    attachments = attachment_names(chart_paths, run_id)

    return render_email_html(
        body_lines,
        build_ticker_rows(results),
        summary=summary,
        market_trend=market_trend,
        divergence_items=build_divergence_items(results),
        generated_on=f"{datetime.now().strftime('%Y-%m-%d %H:%M')} | run {run_id}",
        attachments=attachments,
        insider=insider,
        ml_avoid=ml_avoid,
    )


def send_email_report(
    results: list[dict],
    run_id: str,
    smtp_config: SmtpConfig,
    chart_paths: list[str] | None = None,
    market_trend: dict | None = None,
    funnel: dict | None = None,
    insider: dict | None = None,
    ml_avoid: dict | None = None,
) -> None:
    """Compose and send the HTML email report via SMTP."""
    if not smtp_config.user or not smtp_config.password:
        raise ValueError("SMTP_USER and SMTP_PASSWORD must be configured before sending email.")

    if not smtp_config.recipients:
        raise ValueError("At least one recipient must be specified in REPORT_EMAIL_TO.")

    summary = build_report_summary(results)

    msg = EmailMessage()
    # Put the day's headline counts in the subject: on a phone the subject is
    # often all that gets read, and most days the answer is "nothing fired".
    # Since the subject may be all that is read, it carries the caveat too.
    signal_total = summary["buy_triggered"] + summary["sell_triggered"]
    headline = (
        f"{signal_total} MACD signal(s), reference only"
        if signal_total
        else "no MACD signals"
    )
    msg["Subject"] = (
        f"US MACD Report {datetime.now().strftime('%Y-%m-%d')} - {headline}"
    )
    msg["From"] = smtp_config.user
    msg["To"] = ", ".join(smtp_config.recipients)

    # Plain-text alternative carries the same content, for clients that reject
    # HTML. Built once and handed to the HTML renderer, which embeds it too.
    body_lines = build_email_body_lines(
        results,
        run_id,
        summary,
        market_trend=market_trend,
        funnel=funnel,
        exposure=summarize_market_correlation(results),
        insider=insider,
        ml_avoid=ml_avoid,
    )
    msg.set_content("\n".join(body_lines))
    msg.add_alternative(
        _build_email_body(
            results,
            run_id,
            chart_paths=chart_paths,
            market_trend=market_trend,
            funnel=funnel,
            insider=insider,
            ml_avoid=ml_avoid,
            summary=summary,
            body_lines=body_lines,
        ),
        subtype="html",
    )

    pdf_report_path = None
    try:
        if chart_paths:
            if len(chart_paths) > 1:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
                    pdf_report_path = temp_pdf.name
                _build_pdf_report(chart_paths, pdf_report_path)
                with open(pdf_report_path, "rb") as handle:
                    pdf_data = handle.read()
                msg.add_attachment(
                    pdf_data,
                    maintype="application",
                    subtype="pdf",
                    filename=f"macd-report-{run_id}.pdf",
                )
            else:
                chart_path = chart_paths[0]
                if chart_path and os.path.isfile(chart_path):
                    with open(chart_path, "rb") as handle:
                        chart_data = handle.read()
                    maintype, subtype = ("application", "octet-stream")
                    guessed_type, _ = mimetypes.guess_type(chart_path)
                    if guessed_type:
                        maintype, subtype = guessed_type.split("/", 1)
                    msg.add_attachment(
                        chart_data,
                        maintype=maintype,
                        subtype=subtype,
                        filename=os.path.basename(chart_path),
                    )

        if smtp_config.port == 465:
            smtp_client = smtplib.SMTP_SSL(smtp_config.host, smtp_config.port, timeout=30)
        else:
            smtp_client = smtplib.SMTP(smtp_config.host, smtp_config.port, timeout=30)

        with smtp_client as server:
            if smtp_config.port != 465:
                server.starttls()
            server.login(smtp_config.user, smtp_config.password)
            server.send_message(msg)
    finally:
        if pdf_report_path and os.path.isfile(pdf_report_path):
            try:
                os.remove(pdf_report_path)
            except OSError:
                logger.warning("send_email_report: failed to remove temp PDF %s", pdf_report_path)



def enrich_results(
    results: list[dict],
    benchmark: str = BENCHMARK_TICKER,
    period: int = 300,
) -> None:
    """Attach market correlation, weekly context, and patterns, in place.

    All three enrichments need each ticker's price history, which
    ``run_analysis`` does not return. Doing them in one pass means one refetch
    per ticker instead of three. Threading the frames out of the analysis
    pipeline would avoid the refetch entirely, but would change the shape of
    every result dict and the API response with it -- not worth it at
    watchlist size.

    Each enrichment is independently guarded: pattern detection failing on one
    ticker must not cost that ticker its correlation figures, let alone sink
    the report.
    """
    try:
        index_df = fetch_data(benchmark, period=period)
    except Exception as exc:
        logger.warning("enrich: failed to fetch benchmark %s: %s", benchmark, exc)
        index_df = None

    if index_df is None or index_df.empty:
        logger.warning("enrich: no benchmark data for %s; skipping correlation", benchmark)
        index_df = None

    for result in results:
        ticker = result.get("ticker")
        if not ticker or result.get("error"):
            continue

        # One long fetch: the weekly MACD needs ~160 weekly bars (see
        # us_macd_weekly._MIN_WEEKLY_BARS); correlation and patterns keep the
        # report's usual window, sliced from the same frame.
        try:
            long_df = fetch_data(ticker, period=max(period, WEEKLY_HISTORY_DAYS))
        except Exception as exc:
            logger.warning("enrich: fetch failed for %s: %s", ticker, exc)
            continue

        if long_df is None or long_df.empty:
            continue
        stock_df = long_df.tail(period)
        result["last_close"] = float(long_df["close"].iloc[-1])
        # All-time high / low, adjusted to today's terms (us_price_range.py); missing -> not shown
        result["all_time"] = all_time_range(ticker)

        # Beta of the benchmark against itself carries no information.
        if index_df is not None and ticker != benchmark:
            try:
                result["market_corr"] = compute_market_correlation(stock_df, index_df)
            except Exception as exc:
                logger.warning("enrich: correlation failed for %s: %s", ticker, exc)

        try:
            weekly = analyze_weekly(long_df)
            result["weekly"] = weekly
            result["confluence"] = compute_confluence(result, weekly)
        except Exception as exc:
            logger.warning("enrich: weekly analysis failed for %s: %s", ticker, exc)

        try:
            patterns = detect_all_patterns(stock_df)
            result["patterns"] = [
                {
                    "name": p.pattern_type.value,
                    "confidence": p.confidence,
                    "breakout": p.breakout_idx is not None,
                    "notes": p.notes,
                }
                for p in patterns
            ]
        except Exception as exc:
            logger.warning("enrich: pattern detection failed for %s: %s", ticker, exc)


def verify_smtp_login(smtp_config: SmtpConfig) -> None:
    """Open an SMTP session and authenticate, then disconnect.

    Called before the analysis runs. Authentication is the most common way a
    scheduled report fails, and without this check the credentials are not
    exercised until after several minutes of downloading and charting -- the
    work is finished and then thrown away. Failing in the first seconds makes
    the cause obvious and the retry cheap.
    """
    try:
        if smtp_config.port == 465:
            client = smtplib.SMTP_SSL(smtp_config.host, smtp_config.port, timeout=30)
        else:
            client = smtplib.SMTP(smtp_config.host, smtp_config.port, timeout=30)

        with client as server:
            if smtp_config.port != 465:
                server.starttls()
            server.login(smtp_config.user, smtp_config.password)
    except smtplib.SMTPAuthenticationError as exc:
        # Actions masks secret values in logs, so echoing them back says
        # nothing. Report their shape instead: length and character class are
        # enough to identify a wrong-format credential and reveal nothing
        # reusable. The password is described, never printed.
        password = smtp_config.password
        checks = [
            f"user length {len(smtp_config.user)}",
            f"user looks like an email: {'@' in smtp_config.user}",
            f"password length {len(password)} (a Gmail App Password is 16)",
            f"password is all lowercase letters: "
            f"{password.isalpha() and password.islower()}",
        ]

        hint = (
            "For Gmail, a 535 means one of: SMTP_PASSWORD is a normal account "
            "password rather than an App Password; 2-Step Verification is off "
            "(App Passwords cannot be created without it); SMTP_USER is not the "
            "full address; or the App Password was revoked."
        )
        if len(password) != 16:
            hint = (
                f"SMTP_PASSWORD is {len(password)} characters, but a Gmail App "
                "Password is exactly 16. This is very likely the problem."
            ) + " " + hint

        raise RuntimeError(
            f"SMTP authentication failed at {smtp_config.host}:{smtp_config.port} "
            f"-- {exc.smtp_code} {exc.smtp_error!r}. "
            f"Credential shape: {'; '.join(checks)}. {hint}"
        ) from exc

    logger.info("smtp preflight: authenticated as %s", smtp_config.user)


def _run_report_now() -> None:
    tickers = _load_default_tickers()
    if not tickers:
        raise RuntimeError("No default tickers available for scheduled reporting.")

    smtp_config = load_smtp_config_from_env()
    verify_smtp_login(smtp_config)

    run_id = _new_run_id()
    output_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(output_dir, exist_ok=True)

    results = run_analysis(
        tickers,
        output_dir=output_dir,
        period=300,
        lookback=60,
        order="desc",
        fast=12,
        slow=26,
        signal_period=9,
    )

    enrich_results(results)

    # Market trend is a nice-to-have: a failure here must not cost us the
    # per-ticker report, which is the part that actually drives decisions.
    try:
        market_trend = analyze_market_trend()
    except Exception as exc:
        logger.warning("run_report_now: market trend analysis failed: %s", exc)
        market_trend = None

    # Open-market insider buys at S&P 500 companies (SEC Form 4): a weak
    # reference, never scored. recent_insider_buys never raises; a failure
    # comes back as status "failed" and the section says so.
    insider = recent_insider_buys()

    # Small/mid-cap ML bottom 10, published weekly by the local task, with live
    # market data for a short decision: a weak reference, never scored. None
    # when switched off; never raises on a failed fetch.
    ml_avoid = attach_market_data(load_avoid())

    # Funnel compares pre- and post-filter results, so build it from both.
    fresh_results = filter_fresh_signals(results)
    funnel = build_signal_funnel(results, fresh_results)

    chart_paths: list[str] = []
    for result in fresh_results:
        candidate = result.get("chart_url")
        if not candidate or not os.path.isfile(candidate):
            continue
        if _is_triggered(result.get("buy_signal")):
            chart_paths.append(candidate)
            continue
        for signal_obj in (result.get("sell_signals", []) or []):
            if _is_triggered(signal_obj):
                chart_paths.append(candidate)
                break

    send_email_report(
        fresh_results,
        run_id,
        smtp_config,
        chart_paths=chart_paths,
        market_trend=market_trend,
        funnel=funnel,
        insider=insider,
        ml_avoid=ml_avoid,
    )
    logger.info("run_report_now: email report sent for run_id=%s", run_id)


def run_scheduler(
    stop_event: threading.Event,
    schedule_time: str,
    timezone: str,
    run_on_start: bool,
) -> None:
    """Daemon thread: sleep until schedule_time, run analysis + email."""
    try:
        tz = ZoneInfo(timezone)
    except Exception as exc:
        raise ValueError(f"Invalid timezone: {timezone}") from exc

    _parse_schedule_time(schedule_time)

    if run_on_start and not stop_event.is_set():
        try:
            _run_report_now()
        except Exception:
            logger.exception("run_scheduler: initial run failed")

    while not stop_event.is_set():
        next_run = _next_run_datetime(schedule_time, tz)
        wait_seconds = max(0.0, (next_run - datetime.now(tz)).total_seconds())
        logger.info("run_scheduler: next scheduled run at %s", next_run.isoformat())
        if stop_event.wait(wait_seconds):
            break

        if stop_event.is_set():
            break

        try:
            _run_report_now()
        except Exception:
            logger.exception("run_scheduler: scheduled run failed")

    logger.info("run_scheduler: scheduler thread exiting")


def start_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start ThreadingHTTPServer and scheduler daemon."""
    schedule_enabled = _is_env_truthy(os.getenv("DAILY_SCHEDULE_ENABLED", "false"))
    scheduler_thread: threading.Thread | None = None
    scheduler_stop: threading.Event | None = None

    if schedule_enabled:
        schedule_time = os.getenv("DAILY_SCHEDULE_TIME", "09:30")
        timezone = os.getenv("DAILY_SCHEDULE_TIMEZONE", "America/New_York")
        run_on_start = _is_env_truthy(os.getenv("DAILY_SCHEDULE_RUN_ON_START", "false"))

        _parse_schedule_time(schedule_time)
        try:
            ZoneInfo(timezone)
        except Exception as exc:
            raise ValueError(f"Invalid timezone: {timezone}") from exc

        scheduler_stop = threading.Event()
        scheduler_thread = threading.Thread(
            target=run_scheduler,
            args=(scheduler_stop, schedule_time, timezone, run_on_start),
            daemon=True,
        )
        scheduler_thread.start()
        logger.info(
            "start_server: scheduler started (time=%s timezone=%s run_on_start=%s)",
            schedule_time,
            timezone,
            run_on_start,
        )

    server = ThreadingHTTPServer((host, port), RequestHandler)
    logger.info("start_server: listening on %s:%s", host, port)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("start_server: received KeyboardInterrupt, shutting down")
    finally:
        if scheduler_stop is not None:
            scheduler_stop.set()
            scheduler_thread.join(timeout=5)
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="US Stock MACD Analyzer Web App")
    parser.add_argument(
        "--run-report-now",
        action="store_true",
        help="Run analysis and send email report immediately, then exit (for GitHub Actions)",
    )
    args = parser.parse_args()

    if args.run_report_now:
        _run_report_now()
    else:
        port = int(os.environ.get("PORT", "8000"))
        start_server(host="0.0.0.0", port=port)
