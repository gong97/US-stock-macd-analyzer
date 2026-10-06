"""The small/mid-cap avoid list in the daily report: off, missing, stale, attached."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from us_ml_avoid import format_avoid_lines, load_avoid


def _publish(tmp_path: Path, as_of: str = "2026-10-02") -> Path:
    csv = tmp_path / "us_ml_smallmid.csv"
    csv.write_text("symbol,rank_pct,avoid\nZZZ,0.01,True\nAAA,0.9,False\n", encoding="utf-8")
    (tmp_path / "us_ml_smallmid.meta.json").write_text(json.dumps({
        "as_of": as_of, "names": 2950, "avoid": 295, "avoid_share": 0.1, "evidence": "Weak reference, never scored.",
    }), encoding="utf-8")
    return csv


def test_off_unless_the_path_is_set(tmp_path: Path, monkeypatch) -> None:
    _publish(tmp_path)
    monkeypatch.delenv("US_ML_AVOID_PATH", raising=False)
    assert load_avoid() is None
    assert format_avoid_lines(None) == []


def test_missing_file_is_reported_not_hidden(tmp_path: Path) -> None:
    info = load_avoid(str(tmp_path / "us_ml_smallmid.csv"))
    assert info["status"] == "missing"
    assert "Unavailable" in "\n".join(format_avoid_lines(info))


def test_fresh_ranking_is_described_and_named_by_date(tmp_path: Path) -> None:
    info = load_avoid(str(_publish(tmp_path)), today=date(2026, 10, 6))
    assert info["status"] == "ok"
    assert info["attachment_name"] == "us_ml_smallmid_2026-10-02.csv"
    text = "\n".join(format_avoid_lines(info))
    assert "295" in text and "Large caps are not ranked" in text
    assert "Weak reference, never scored." in text


def test_old_ranking_is_flagged_stale(tmp_path: Path) -> None:
    info = load_avoid(str(_publish(tmp_path, "2026-09-18")), today=date(2026, 10, 6))
    assert info["status"] == "stale"
    assert "Not attached" in "\n".join(format_avoid_lines(info))


def test_email_attaches_the_ranking_only_when_fresh(tmp_path: Path) -> None:
    from us_macd_webapp import SmtpConfig, send_email_report

    config = SmtpConfig(host="smtp.example.com", port=587, user="u@example.com",
                        password="x", recipients=["r@example.com"])
    for today, attached in ((date(2026, 10, 6), True), (date(2026, 10, 30), False)):
        info = load_avoid(str(_publish(tmp_path)), today=today)
        server = MagicMock()
        smtp = MagicMock()
        smtp.__enter__.return_value = server
        with patch("us_macd_webapp.smtplib.SMTP", return_value=smtp):
            send_email_report([{"ticker": "AAPL", "signal": "-", "summary": "-"}], "run-1", config, ml_avoid=info)
        msg = server.send_message.call_args.args[0]
        names = [p.get_filename() for p in msg.iter_attachments()]
        html = msg.get_body(preferencelist=("html",)).get_content()
        assert ("us_ml_smallmid_2026-10-02.csv" in names) is attached
        assert "Small/Mid-Cap ML Avoid List (weak reference)" in html
