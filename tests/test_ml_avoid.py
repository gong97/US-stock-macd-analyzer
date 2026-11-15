"""The ML bottom-10 list in the daily report: off, missing, stale, market data, flags."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from us_ml_avoid import (
    attach_market_data,
    format_avoid_lines,
    load_avoid,
    market_data,
)

BOTTOM = [
    {"symbol": "AAA", "score": -0.21, "rank_pct": 0.0004, "close": 12.5, "position": 1, "eligible": 1500},
    {"symbol": "BBB", "score": -0.18, "rank_pct": 0.0012, "close": 30.0, "position": 2, "eligible": 1500},
]


def _publish(tmp_path: Path, as_of: str = "2026-10-02", trained_through: str | None = "2026-09-17") -> Path:
    meta = tmp_path / "us_ml_smallmid.meta.json"
    meta.write_text(json.dumps({
        "as_of": as_of, "trained_through": trained_through,
        "names": 2410, "list_min_close": 10.0, "bottom": BOTTOM,
        "evidence": "Weak reference, never scored.",
    }), encoding="utf-8")
    return meta


def _history(symbols):
    idx = pd.bdate_range("2026-07-01", periods=40)
    out = {}
    for s in symbols:
        close = pd.Series(range(40, 0, -1), index=idx, dtype=float)       # falling
        out[s] = pd.DataFrame({"Close": close, "High": close * 1.05, "Low": close * 0.95,
                               "Volume": 100_000.0})
    return out


def _info(symbol):
    ts = datetime(2026, 10, 12, tzinfo=timezone.utc).timestamp()
    base = {"shortName": f"{symbol} Corp", "marketCap": 4.2e8, "floatShares": 3.0e7,
            "sharesShort": 6.0e6, "sharesShortPriorMonth": 5.0e6, "shortPercentOfFloat": 0.26,
            "shortRatio": 4.1, "beta": 2.2, "fiftyTwoWeekHigh": 80.0, "fiftyTwoWeekLow": 1.0,
            "sector": "Healthcare", "industry": "Biotechnology", "earningsTimestampStart": ts}
    if symbol == "BBB":
        base.update(shortPercentOfFloat=0.03, shortRatio=1.0, earningsTimestampStart=None)
    return base


def test_off_unless_the_path_is_set(tmp_path: Path, monkeypatch) -> None:
    _publish(tmp_path)
    monkeypatch.delenv("US_ML_AVOID_PATH", raising=False)
    assert load_avoid() is None
    assert format_avoid_lines(None) == []


def test_missing_file_is_reported_not_hidden(tmp_path: Path) -> None:
    info = load_avoid(str(tmp_path / "us_ml_smallmid.meta.json"))
    assert info["status"] == "missing"
    assert "Unavailable" in "\n".join(format_avoid_lines(info))


def test_old_list_is_flagged_stale_and_not_shown(tmp_path: Path) -> None:
    info = attach_market_data(load_avoid(str(_publish(tmp_path, "2026-09-18")), today=date(2026, 10, 6)),
                              fetch=lambda s: {})
    assert info["status"] == "stale"
    text = "\n".join(format_avoid_lines(info))
    assert "Not shown" in text and "AAA" not in text


def test_market_data_and_flags() -> None:
    data = market_data(["AAA", "BBB"], history=_history, info=_info, today=date(2026, 10, 6))
    a, b = data["AAA"], data["BBB"]
    assert a["price"] == 1.0 and a["chg_1d"] == -0.5
    assert a["next_earnings"] == "2026-10-12"
    assert "squeeze risk" in a["flags"] and "earnings inside a 10-day hold" in a["flags"]
    assert "thin trading" in a["flags"]                      # $100K a day
    assert "squeeze risk" not in b["flags"] and "earnings inside a 10-day hold" not in b["flags"]


def test_a_failed_fetch_still_lists_every_name() -> None:
    def broken(_):
        raise RuntimeError("yahoo down")
    data = market_data(["AAA"], history=broken, info=broken, today=date(2026, 10, 6))
    assert data["AAA"]["flags"] == []


def test_section_lists_the_names_with_market_data_and_says_borrow_is_unknown(tmp_path: Path) -> None:
    info = load_avoid(str(_publish(tmp_path)), today=date(2026, 10, 6))
    attach_market_data(info, fetch=lambda s: market_data(s, history=_history, info=_info, today=date(2026, 10, 6)))
    text = "\n".join(format_avoid_lines(info))
    assert "Small/Mid-Cap ML Bottom 10 (weak reference)" in text
    assert "AAA AAA Corp | $1.00 (-50.0%) | ML score -0.2100, #1 lowest of 1500 over $10" in text
    assert "short 26.0% of float, 4.1 days to cover, +20% vs prior month" in text
    assert "Mkt cap $420.0M" in text
    assert "check them at the broker" in text
    assert "! squeeze risk" in text


def test_email_shows_the_list_and_attaches_no_csv(tmp_path: Path) -> None:
    from us_macd_webapp import SmtpConfig, send_email_report

    config = SmtpConfig(host="smtp.example.com", port=587, user="u@example.com",
                        password="x", recipients=["r@example.com"])
    info = load_avoid(str(_publish(tmp_path)), today=date(2026, 10, 6))
    attach_market_data(info, fetch=lambda s: market_data(s, history=_history, info=_info, today=date(2026, 10, 6)))
    server, smtp = MagicMock(), MagicMock()
    smtp.__enter__.return_value = server
    with patch("us_macd_webapp.smtplib.SMTP", return_value=smtp):
        send_email_report([{"ticker": "AAPL", "signal": "-", "summary": "-"}], "run-1", config, ml_avoid=info)
    msg = server.send_message.call_args.args[0]
    names = [p.get_filename() for p in msg.iter_attachments()]
    html = msg.get_body(preferencelist=("html",)).get_content()
    assert not any(n and n.endswith(".csv") for n in names)
    assert "Small/Mid-Cap ML Bottom 10 (weak reference)" in html
    assert "AAA Corp" in html and "squeeze risk" in html


def test_fresh_ranking_from_an_old_model_is_not_shown(tmp_path: Path) -> None:
    """Prediction freshness is not training freshness (outside review 2026-10-06)."""
    for trained in ("2025-11-09", None):
        info = load_avoid(str(_publish(tmp_path, trained_through=trained)), today=date(2026, 10, 6))
        assert info["status"] == "stale" and info["stale_reason"] == "model"
        text = " ".join(format_avoid_lines(info))
        assert "trained only through" in text and "AAA" not in text
    ok = load_avoid(str(_publish(tmp_path)), today=date(2026, 10, 6))
    assert ok["status"] == "ok" and ok["training_lag_days"] == 15


def test_vol_thin_names_are_tagged(tmp_path: Path) -> None:
    meta = _publish(tmp_path)
    payload = json.loads(meta.read_text(encoding="utf-8"))
    payload["bottom"][0]["vol_thin"] = True
    payload["bottom"][1]["vol_thin"] = False
    meta.write_text(json.dumps(payload), encoding="utf-8")
    info = load_avoid(str(meta), today=date(2026, 10, 6))
    attach_market_data(info, fetch=lambda s: market_data(s, history=_history, info=_info, today=date(2026, 10, 6)))
    heads = [r["head"] for r in info["rows"]]
    assert heads[0].endswith("high vol, thin trading: ML more reliable")
    assert "ML more reliable" not in heads[1]


def test_squeeze_flag_at_five_days_to_cover() -> None:
    def info(symbol):
        return {"shortPercentOfFloat": 0.05, "shortRatio": {"AT5": 5.0, "UNDER5": 4.9}[symbol]}

    rows = market_data(["AT5", "UNDER5"], history=lambda s: {}, info=info, today=date(2026, 10, 6))
    assert "squeeze risk" in rows["AT5"]["flags"]
    assert "squeeze risk" not in rows["UNDER5"]["flags"]


def test_section_explains_how_the_flags_are_computed(tmp_path: Path) -> None:
    from us_email_render import render_ml_avoid_html

    info = load_avoid(str(_publish(tmp_path)), today=date(2026, 10, 6))
    attach_market_data(info, fetch=lambda s: market_data(s, history=_history, info=_info, today=date(2026, 10, 6)))
    text = "\n".join(format_avoid_lines(info))
    html_text = render_ml_avoid_html(info)
    for out in (text, html_text):
        assert "squeeze risk = short interest &gt;= 20% of float" in out or "squeeze risk = short interest >= 20% of float" in out
        assert "5 days to cover (shares short / average daily volume)" in out


def test_zero_is_shown_as_zero_and_beta_is_rounded() -> None:
    from us_ml_avoid import describe_rows

    info = {"bottom": [{"symbol": "ZZ", "score": -0.5, "close": 12.0}], "list_min_close": 10.0}
    market = {"ZZ": {"price": 12.0, "chg_1d": 0.0, "shortRatio": 0.0, "beta": 1.23456}}
    row = describe_rows(info, market)[0]
    assert "0.0 days to cover" in row["size"]
    assert "beta 1.23 |" in row["context"]
