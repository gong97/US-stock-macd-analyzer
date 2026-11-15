import os
import smtplib
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from us_macd_webapp import (
    _run_report_now,
    load_smtp_config_from_env,
    send_email_report,
    verify_smtp_login,
)
from us_macd_analyzer import SmtpConfig


def test_email_missing_credentials_raises() -> None:
    env = {
        "SMTP_HOST": "smtp.gmail.com",
        "SMTP_PORT": "587",
        "REPORT_EMAIL_TO": "recipient@example.com",
    }

    with patch.dict(os.environ, env, clear=True):
        with pytest.raises(ValueError, match="SMTP_USER and SMTP_PASSWORD must be configured"):
            load_smtp_config_from_env()


def test_send_email_report_sends_message_and_attaches_chart(tmp_path: Path) -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="secret",
        recipients=["recipient1@example.com", "recipient2@example.com"],
    )
    results = [
        {"ticker": "AAPL", "signal": "buy", "summary": "MACD bullish"},
        {"ticker": "MSFT", "signal": "sell", "summary": "Negative divergence"},
    ]
    chart_file = tmp_path / "report.png"
    chart_file.write_bytes(b"PNGDATA")

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp) as smtp_constructor:
        send_email_report(results, "run-123", smtp_config, chart_paths=[str(chart_file)])

    smtp_constructor.assert_called_once_with("smtp.example.com", 587, timeout=30)
    mock_server.starttls.assert_called_once()
    mock_server.login.assert_called_once_with("sender@example.com", "secret")
    mock_server.send_message.assert_called_once()

    sent_message = mock_server.send_message.call_args.args[0]
    # Subject leads with the day's signal count so it is readable from a phone
    # notification without opening the message.
    assert sent_message["Subject"].startswith("US MACD Report ")
    assert "no MACD signals" in sent_message["Subject"]
    assert sent_message["From"] == "sender@example.com"
    assert sent_message["To"] == "recipient1@example.com, recipient2@example.com"
    assert sent_message.get_body(preferencelist=("html",)) is not None
    assert any(part.get_filename() == "report.png" for part in sent_message.iter_attachments())


def test_send_email_report_attaches_all_charts_as_pdf(tmp_path: Path) -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="secret",
        recipients=["recipient@example.com"],
    )
    results = [
        {"ticker": "AAPL", "signal": "buy", "summary": "MACD bullish"},
        {"ticker": "MSFT", "signal": "sell", "summary": "Negative divergence"},
    ]
    chart_file_1 = tmp_path / "report-aapl.png"
    chart_file_2 = tmp_path / "report-msft.png"

    fig = plt.figure()
    plt.plot([1, 2, 3], [1, 4, 9])
    fig.savefig(chart_file_1)
    plt.close(fig)

    fig = plt.figure()
    plt.plot([1, 2, 3], [9, 4, 1])
    fig.savefig(chart_file_2)
    plt.close(fig)

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        send_email_report(
            results,
            "run-123",
            smtp_config,
            chart_paths=[str(chart_file_1), str(chart_file_2)],
        )

    sent_message = mock_server.send_message.call_args.args[0]
    attachments = list(sent_message.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "macd-report-run-123.pdf"
    html = sent_message.get_body(preferencelist=("html",)).get_content()
    assert "macd-report-run-123.pdf" in html


def test_send_email_report_uses_buy_sell_signals_if_no_precomputed_signal_keys(tmp_path: Path) -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="secret",
        recipients=["recipient@example.com"],
    )
    results = [
        {
            "ticker": "AAPL",
            "buy_signal": {"trigger_type": "ma_cross"},
            "sell_signals": [],
        },
        {
            "ticker": "MSFT",
            "buy_signal": None,
            "sell_signals": [{"trigger_type": "macd_dead_cross"}],
        },
    ]
    chart_file = tmp_path / "report.png"
    chart_file.write_bytes(b"PNGDATA")

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        send_email_report(results, "run-123", smtp_config, chart_paths=[str(chart_file)])

    sent_message = mock_server.send_message.call_args.args[0]
    html = sent_message.get_body(preferencelist=("html",)).get_content()
    assert "AAPL" in html
    assert "buy" in html
    assert "ma_cross" in html
    assert "MSFT" in html
    assert "sell" in html
    assert "macd_dead_cross" in html


def test_send_email_report_ignores_prereq_failed_buy_signals(tmp_path: Path) -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="secret",
        recipients=["recipient@example.com"],
    )
    results = [
        {
            "ticker": "AAPL",
            "buy_signal": {"trigger_type": "prereq_failed", "prerequisites_met": False},
            "sell_signals": [],
        },
    ]
    chart_file = tmp_path / "report.png"
    chart_file.write_bytes(b"PNGDATA")

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        send_email_report(results, "run-123", smtp_config, chart_paths=[str(chart_file)])

    sent_message = mock_server.send_message.call_args.args[0]
    html = sent_message.get_body(preferencelist=("html",)).get_content()
    assert "AAPL" in html
    # A prereq_failed buy signal must not be presented as a signal: the ticker
    # still appears, but with no trigger and a zero buy count.
    assert "prereq_failed" not in html
    assert "MACD buy (ref)" in html
    assert "MACD (ref): -" in html



# ── SMTP preflight ────────────────────────────────────────────────────────────
# Authentication is the most common scheduled-run failure. These cover the
# preflight that surfaces it before the analysis work rather than after.


def test_verify_smtp_login_succeeds_and_disconnects() -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=587,
        user="sender@example.com",
        password="secret",
        recipients=["recipient@example.com"],
    )

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp) as constructor:
        verify_smtp_login(smtp_config)

    constructor.assert_called_once_with("smtp.example.com", 587, timeout=30)
    mock_server.starttls.assert_called_once()
    mock_server.login.assert_called_once_with("sender@example.com", "secret")
    # Preflight only proves credentials work; it must not send anything.
    mock_server.send_message.assert_not_called()


def test_verify_smtp_login_uses_ssl_on_port_465() -> None:
    smtp_config = SmtpConfig(
        host="smtp.example.com",
        port=465,
        user="sender@example.com",
        password="secret",
        recipients=["recipient@example.com"],
    )

    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP_SSL", return_value=mock_smtp) as constructor:
        verify_smtp_login(smtp_config)

    constructor.assert_called_once_with("smtp.example.com", 465, timeout=30)
    # Implicit TLS on 465: STARTTLS would be a protocol error.
    mock_server.starttls.assert_not_called()
    mock_server.login.assert_called_once()


def test_verify_smtp_login_auth_error_names_app_password() -> None:
    """A 535 must point at the App Password, the actual cause for Gmail."""
    smtp_config = SmtpConfig(
        host="smtp.gmail.com",
        port=587,
        user="sender@gmail.com",
        password="plain-login-password",
        recipients=["recipient@example.com"],
    )

    mock_server = MagicMock()
    mock_server.login.side_effect = smtplib.SMTPAuthenticationError(
        535, b"5.7.8 Username and Password not accepted."
    )
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        with pytest.raises(RuntimeError, match="App Password"):
            verify_smtp_login(smtp_config)


def test_run_report_now_checks_smtp_before_analysis() -> None:
    """Preflight must run before run_analysis, or the work is wasted on failure."""
    calls: list[str] = []

    smtp_config = SmtpConfig(
        host="smtp.gmail.com",
        port=587,
        user="sender@gmail.com",
        password="bad",
        recipients=["recipient@example.com"],
    )

    def fake_verify(_config: SmtpConfig) -> None:
        calls.append("verify")
        raise RuntimeError("SMTP authentication failed")

    def fake_analysis(*_args, **_kwargs):
        calls.append("analysis")
        return []

    with patch("us_macd_webapp._load_default_tickers", return_value=[("AAPL", "Apple")]), \
         patch("us_macd_webapp.load_smtp_config_from_env", return_value=smtp_config), \
         patch("us_macd_webapp.verify_smtp_login", side_effect=fake_verify), \
         patch("us_macd_webapp.run_analysis", side_effect=fake_analysis):
        with pytest.raises(RuntimeError, match="SMTP authentication failed"):
            _run_report_now()

    assert calls == ["verify"], "analysis must not run once the preflight fails"


def test_app_password_spaces_are_stripped() -> None:
    """Google shows App Passwords space-separated; the spaces are display only."""
    env = {
        "SMTP_HOST": "smtp.gmail.com",
        "SMTP_PORT": "587",
        "SMTP_USER": "  sender@gmail.com  ",
        "SMTP_PASSWORD": "abcd efgh ijkl mnop",
        "REPORT_EMAIL_TO": "recipient@example.com",
    }

    with patch.dict(os.environ, env, clear=True):
        config = load_smtp_config_from_env()

    assert config.password == "abcdefghijklmnop"
    assert config.user == "sender@gmail.com"


def test_blank_smtp_port_falls_back_to_default() -> None:
    """A present-but-empty variable must not reach int()."""
    env = {
        "SMTP_HOST": "smtp.gmail.com",
        "SMTP_PORT": "",
        "SMTP_USER": "sender@gmail.com",
        "SMTP_PASSWORD": "abcdefghijklmnop",
        "REPORT_EMAIL_TO": "recipient@example.com",
    }

    with patch.dict(os.environ, env, clear=True):
        config = load_smtp_config_from_env()

    assert config.port == 587


def test_auth_error_reports_shape_without_leaking_password() -> None:
    smtp_config = SmtpConfig(
        host="smtp.gmail.com",
        port=587,
        user="sender@gmail.com",
        password="not-an-app-password",
        recipients=["recipient@example.com"],
    )

    mock_server = MagicMock()
    mock_server.login.side_effect = smtplib.SMTPAuthenticationError(
        535, b"5.7.8 Username and Password not accepted."
    )
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        with pytest.raises(RuntimeError) as excinfo:
            verify_smtp_login(smtp_config)

    message = str(excinfo.value)
    # Diagnoses the length mismatch...
    assert "19 characters" in message
    assert "exactly 16" in message
    # ...without ever echoing the credential itself.
    assert "not-an-app-password" not in message


def test_run_analysis_keeps_watchlist_order(monkeypatch, tmp_path) -> None:
    """The composite score no longer ranks anything; the watchlist order stands."""
    import us_macd_analyzer

    scores = {"AAA": 0.0, "BBB": 3.0, "CCC": 1.0}

    def fake_analyze(ticker, **kwargs):
        return {"ticker": ticker, "skills": {"composite_score": scores[ticker]}, "error": None}

    monkeypatch.setattr(us_macd_analyzer, "analyze_ticker", fake_analyze)
    results = us_macd_analyzer.run_analysis(
        [("AAA", ""), ("BBB", ""), ("CCC", "")], output_dir=str(tmp_path)
    )
    assert [r["ticker"] for r in results] == ["AAA", "BBB", "CCC"]


def test_plain_text_body_has_no_score_or_buy_label() -> None:
    from us_macd_webapp import build_email_body_lines, build_report_summary

    result = {
        "ticker": "AAPL", "name": "Apple", "error": None,
        "skills": {"composite_score": 2.0, "skill_1": True, "skill_6": True,
                   "danger": None},
    }
    text = "\n".join(build_email_body_lines([result], "run", build_report_summary([result])))
    assert "score:" not in text and "label:" not in text and "Strong Buy" not in text
    assert "skills: pullback, trend" in text


def test_divergence_list_shows_the_dates_of_the_two_extremes() -> None:
    from us_macd_webapp import build_divergence_items

    items = build_divergence_items([
        {"ticker": "MSFT", "name": "Microsoft", "has_bearish_divergence": True,
         "divergence_spans": {"bearish": ["2026-08-20", "2026-09-25"]}},
        {"ticker": "OLD", "name": "No spans recorded", "has_bullish_divergence": True},
    ])
    assert items[0]["divergences"] == ["bearish divergence (2026-08-20 ~ 2026-09-25)"]
    assert items[1]["divergences"] == ["bullish divergence"]


def test_pending_buy_signal_is_not_counted_as_triggered() -> None:
    """A pending setup is shown as pending on its row, never as a fired signal in the counts."""
    from us_macd_webapp import build_report_summary, build_ticker_rows

    pending = {
        "ticker": "AAPL",
        "has_bullish_divergence": True,
        "buy_signal": {"trigger_type": "pending", "prerequisites_met": True, "trigger_date": None},
        "sell_signals": [],
    }
    fired = {
        "ticker": "MSFT",
        "has_bullish_divergence": True,
        "buy_signal": {"trigger_type": "ma_cross", "prerequisites_met": True, "trigger_date": "2026-11-10"},
        "sell_signals": [],
    }

    summary = build_report_summary([pending, fired])
    assert summary["buy_triggered"] == 1
    assert summary["sell_triggered"] == 0

    rows = {row["ticker"]: row for row in build_ticker_rows([pending, fired])}
    assert rows["AAPL"]["signal"] == "pending"
    assert rows["AAPL"]["summary"] == "Awaiting trigger"
    assert rows["MSFT"]["signal"] == "buy"


def test_subject_ignores_pending_setups() -> None:
    """The subject said "1 MACD signal(s)" for a setup that had not fired; the funnel said otherwise."""
    smtp_config = SmtpConfig(
        host="smtp.example.com", port=587, user="sender@example.com", password="secret",
        recipients=["recipient@example.com"],
    )
    results = [{
        "ticker": "AAPL",
        "buy_signal": {"trigger_type": "pending", "prerequisites_met": True},
        "sell_signals": [],
    }]
    mock_server = MagicMock()
    mock_smtp = MagicMock()
    mock_smtp.__enter__.return_value = mock_server

    with patch("us_macd_webapp.smtplib.SMTP", return_value=mock_smtp):
        send_email_report(results, "run-123", smtp_config)

    assert "no MACD signals" in mock_server.send_message.call_args.args[0]["Subject"]
