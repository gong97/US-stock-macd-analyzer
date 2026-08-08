"""Email the generated valuation report.

Sends the Markdown report as both a plain-text body and an attachment. The
attachment matters: valuation reports run long, and some clients truncate
large bodies while others reflow the Markdown tables into unreadable text.

Reuses the SMTP conventions established in us_macd_webapp.py -- App Password
whitespace stripping and blank-port handling included, since those were both
real failures on the daily report.
"""

from __future__ import annotations

import os
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

REPORT_PATH = Path("valuation_report.md")


def _split_recipients(raw: str) -> list[str]:
    return [item.strip() for item in (raw or "").split(",") if item.strip()]


def main() -> int:
    if not REPORT_PATH.is_file() or REPORT_PATH.stat().st_size == 0:
        print(f"::error::{REPORT_PATH} is missing or empty")
        return 1

    report = REPORT_PATH.read_text(encoding="utf-8")
    ticker = os.environ.get("TICKER", "").strip().upper() or "UNKNOWN"

    host = (os.environ.get("SMTP_HOST") or "smtp.gmail.com").strip()

    # A present-but-empty variable is a real value, so getenv's default does
    # not apply and int("") would raise.
    port_raw = (os.environ.get("SMTP_PORT") or "").strip()
    port = int(port_raw) if port_raw else 587

    user = (os.environ.get("SMTP_USER") or "").strip()
    # Google displays App Passwords space-separated; the spaces are not part
    # of the credential.
    password = "".join((os.environ.get("SMTP_PASSWORD") or "").split())
    recipients = _split_recipients(os.environ.get("REPORT_EMAIL_TO", ""))

    if not user or not password:
        print("::error::SMTP_USER and SMTP_PASSWORD must be set")
        return 1
    if not recipients:
        print("::error::REPORT_EMAIL_TO must list at least one recipient")
        return 1

    message = EmailMessage()
    message["Subject"] = (
        f"[US Valuation] {ticker} — {datetime.now().strftime('%Y-%m-%d')}"
    )
    message["From"] = user
    message["To"] = ", ".join(recipients)
    message.set_content(report)

    message.add_attachment(
        report.encode("utf-8"),
        maintype="text",
        subtype="markdown",
        filename=f"{ticker}_valuation_{datetime.now().strftime('%Y%m%d')}.md",
    )

    try:
        if port == 465:
            client = smtplib.SMTP_SSL(host, port, timeout=30)
        else:
            client = smtplib.SMTP(host, port, timeout=30)

        with client as server:
            if port != 465:
                server.starttls()
            server.login(user, password)
            server.send_message(message)

    except smtplib.SMTPAuthenticationError as exc:
        print(
            f"::error::SMTP authentication failed for {host}:{port} — "
            f"{exc.smtp_code}. Password length {len(password)} "
            "(a Gmail App Password is 16 characters)."
        )
        return 1
    except Exception as exc:
        print(f"::error::Failed to send valuation email: {exc}")
        return 1

    print(f"Valuation report emailed to {len(recipients)} recipient(s): {ticker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
