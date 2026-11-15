"""Recent insider buying (SEC Form 4): parsing, aggregation, failure reporting, rendering. No network."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

import us_insider
from us_email_render import render_email_html, render_insider_buys_html
from us_insider import aggregate, format_insider_lines, parse_form4, parse_index, recent_insider_buys

INDEX_TEXT = """Description:           Daily Index of EDGAR Dissemination Feed by Form Type
Form Type   Company Name                                                  CIK         Date Filed  File Name
---------------------------------------------------------------------------------------------------------------------------------------------
3                Some Holder LLC                                               1111111     20261001    edgar/data/1111111/0001111111-26-000001.txt
4                Example Corp                                                  320193      20261001    edgar/data/320193/0000320193-26-000010.txt
4                DOE JOHN                                                      1999999     20261001    edgar/data/320193/0000320193-26-000010.txt
4/A              Example Corp                                                  320193      20261001    edgar/data/320193/0000320193-26-000011.txt
8-K              Example Corp                                                  320193      20261001    edgar/data/320193/0000320193-26-000012.txt
"""


def form4(doc_type="4", owner_rel="<isDirector>1</isDirector><isOfficer>true</isOfficer>"
          "<officerTitle>Chief Executive Officer</officerTitle>", issuer_cik="0000320193"):
    return f"""<SEC-DOCUMENT>header
<XML>
<?xml version="1.0"?>
<ownershipDocument>
  <documentType>{doc_type}</documentType>
  <issuer><issuerCik>{issuer_cik}</issuerCik><issuerTradingSymbol>exm</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>DOE JOHN</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>{owner_rel}</reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-09-29</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>10000</value></transactionShares>
        <transactionPricePerShare><value>150.5</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-09-30</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>500</value></transactionShares>
        <transactionPricePerShare><value>151</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
</XML>
</SEC-DOCUMENT>"""


ISSUERS = {320193: ("EXM", "Example Corp"), 789019: ("OTH", "Other Inc")}


def test_parse_index_keeps_form4_rows_only() -> None:
    rows = parse_index(INDEX_TEXT)
    assert [r["cik"] for r in rows] == [320193, 1999999]
    assert {r["path"] for r in rows} == {"edgar/data/320193/0000320193-26-000010.txt"}
    assert rows[0]["date"] == "20261001"


def test_parse_form4_takes_open_market_purchases_only() -> None:
    parsed = parse_form4(form4())
    assert parsed["issuer_cik"] == 320193
    assert parsed["symbol"] == "EXM"
    assert parsed["buys"] == [{"date": "2026-09-29", "shares": 10000.0, "price": 150.5}]
    owner = parsed["owners"][0]
    assert owner["director"] and owner["officer"] and not owner["ten_pct"]
    assert owner["title"] == "Chief Executive Officer"


def test_parse_form4_skips_amendments_and_garbage() -> None:
    assert parse_form4(form4(doc_type="4/A")) is None
    assert parse_form4("no xml here") is None


def test_aggregate_sums_per_issuer_and_keeps_tested_roles_only() -> None:
    a = {**parse_form4(form4()), "filed": "20260930"}
    b = {**parse_form4(form4(owner_rel="<isTenPercentOwner>1</isTenPercentOwner>")), "filed": "20261001"}
    other_only = {**parse_form4(form4(owner_rel="<isOther>1</isOther>", issuer_cik="789019")), "filed": "20261001"}
    not_sp500 = {**parse_form4(form4(issuer_cik="555")), "filed": "20261001"}
    rows = aggregate([a, b, other_only, not_sp500], ISSUERS)
    assert len(rows) == 1
    row = rows[0]
    assert row["ticker"] == "EXM" and row["filings"] == 2
    assert row["value"] == pytest.approx(2 * 10000 * 150.5)
    assert row["roles"] == ["Chief Executive Officer", "10% owner"]
    assert (row["first_filed"], row["last_filed"]) == ("20260930", "20261001")


def test_without_user_agent_the_section_is_not_fetched(monkeypatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert recent_insider_buys() == {"status": "no_agent", "items": []}


class FakeSec:
    """Index for weekdays except 2026-09-28 (a 'holiday'); every filing is the same Form 4."""

    count = 0

    def __init__(self, agent: str):
        self.agent = agent

    def get(self, url: str):
        FakeSec.count += 1
        if "form.20260928" in url or "form.20261005" in url:
            return None
        if "daily-index" in url:
            return INDEX_TEXT
        return form4()


def test_window_skips_missing_days_and_reports_ok(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "test-project test@example.com")
    monkeypatch.setattr(us_insider, "CACHE_DIR", tmp_path / "insider_daily")
    monkeypatch.setattr(us_insider, "_Sec", FakeSec)
    monkeypatch.setattr(us_insider, "_sp500_issuers", lambda: ISSUERS)
    result = recent_insider_buys(today=date(2026, 10, 5))
    assert result["status"] == "ok"
    # ten weekdays back from 2026-10-05, minus the two missing days
    assert result["window"] == ["2026-09-18", "2026-10-02"]
    assert result["filings"] == 1  # the same accession under issuer and owner is fetched once
    assert result["items"][0]["ticker"] == "EXM"
    # a second run reads the cache. The missing day a week back is settled and
    # cached as missing; only today's, which may still be published, is asked again.
    FakeSec.count = 0
    recent_insider_buys(today=date(2026, 10, 5))
    assert FakeSec.count == 1


def test_failure_is_reported_not_turned_into_an_empty_list(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "test-project test@example.com")
    monkeypatch.setattr(us_insider, "CACHE_DIR", tmp_path / "insider_daily")

    def boom():
        raise RuntimeError("constituents unreachable")

    monkeypatch.setattr(us_insider, "_sp500_issuers", boom)
    result = recent_insider_buys(today=date(2026, 10, 5))
    assert result["status"] == "failed"
    assert "constituents unreachable" in result["error"]


class FakeResponse:
    def __init__(self, status: int, kind: str, text: str = ""):
        self.status_code, self.headers, self.text = status, {"Content-Type": kind}, text


def test_missing_file_403_is_none_but_block_page_raises(monkeypatch) -> None:
    monkeypatch.setattr(us_insider, "MIN_INTERVAL", 0.0)
    sec = us_insider._Sec("test-project test@example.com")
    sec.session = type("S", (), {"get": lambda self, url, timeout: FakeResponse(403, "application/xml")})()
    assert sec.get("https://www.sec.gov/Archives/missing") is None
    sec.session = type("S", (), {"get": lambda self, url, timeout: FakeResponse(403, "text/html")})()
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        sec.get("https://www.sec.gov/Archives/blocked")


ITEM = {"ticker": "EXM", "name": "Example Corp", "value": 1_505_000.0, "filings": 2,
        "insiders": ["DOE JOHN"], "roles": ["Chief Executive Officer"],
        "first_filed": "20260930", "last_filed": "20261001"}


@pytest.mark.parametrize("insider,expected", [
    ({"status": "ok", "items": [ITEM], "window": ["2026-09-21", "2026-10-02"]}, "$1.5M"),
    ({"status": "ok", "items": [], "window": ["2026-09-21", "2026-10-02"]}, "No open-market buys"),
    ({"status": "failed", "items": [], "error": "HTTP 503"}, "not the same as no buying"),
    ({"status": "no_agent", "items": []}, "SEC_USER_AGENT"),
])
def test_render_states(insider, expected) -> None:
    assert expected in render_insider_buys_html(insider)
    assert expected.replace("not the same", "Not the same") in "\n".join(format_insider_lines(insider)) \
        or expected in "\n".join(format_insider_lines(insider))


def test_render_skips_when_not_passed() -> None:
    assert render_insider_buys_html(None) == ""
    assert format_insider_lines(None) == []


def test_report_wiring_carries_the_section() -> None:
    from us_macd_webapp import build_email_body_lines

    insider = {"status": "ok", "items": [ITEM], "window": ["2026-09-21", "2026-10-02"]}
    summary = {"total": 0, "ok": 0, "failed": 0, "with_divergence": 0, "buy_triggered": 0, "sell_triggered": 0}
    lines = build_email_body_lines([], "run", summary, insider=insider)
    assert any("Recent Insider Buying" in line for line in lines)
    html = render_email_html([], [], summary=summary, insider=insider)
    assert "Recent Insider Buying" in html and "EXM" in html


def test_daily_workflow_passes_the_agent_and_keeps_the_cache() -> None:
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily-report.yml"
    content = workflow.read_text(encoding="utf-8")
    assert "SEC_USER_AGENT: ${{ secrets.SEC_USER_AGENT }}" in content
    assert "cache/insider_daily" in content


def test_no_wait_after_the_last_failed_attempt(monkeypatch) -> None:
    monkeypatch.setattr(us_insider, "MIN_INTERVAL", 0.0)
    waits: list[float] = []
    monkeypatch.setattr(us_insider.time, "sleep", waits.append)
    sec = us_insider._Sec("test-project test@example.com")
    sec.session = type("S", (), {"get": lambda self, url, timeout: FakeResponse(503, "text/html")})()
    with pytest.raises(RuntimeError, match="HTTP 503"):
        sec.get("https://www.sec.gov/Archives/down")
    assert waits == [1, 2, 4]  # between the four tries, none after the last
