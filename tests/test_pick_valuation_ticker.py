"""pick_valuation_ticker: holdings first (re-valued about monthly), then longest without a report."""

from datetime import date

from pick_valuation_ticker import latest_report_dates, queue


def test_unvalued_holding_comes_first():
    q = queue(["TSLA"], ["AAPL", "MSFT"], {}, date(2026, 10, 17))
    assert [t for t, _ in q] == ["TSLA", "AAPL", "MSFT"]


def test_fresh_holding_waits_behind_never_valued_rotation_names():
    latest = {"TSLA": "20261010"}
    q = queue(["TSLA"], ["AAPL", "MSFT"], latest, date(2026, 10, 17))
    assert [t for t, _ in q] == ["AAPL", "MSFT", "TSLA"]


def test_stale_holding_jumps_the_queue_again():
    latest = {"TSLA": "20260901", "AAPL": "20260801"}
    q = queue(["TSLA"], ["AAPL", "MSFT"], latest, date(2026, 10, 17))
    assert q[0][0] == "TSLA"            # 46 days > 30-day refresh
    assert [t for t, _ in q][1:] == ["MSFT", "AAPL"]


def test_report_dates_parsed_from_archive_names(tmp_path):
    d = tmp_path / "2026" / "10"
    d.mkdir(parents=True)
    (d / "BRK-B_20261012.md").write_text("x")
    (d / "BRK-B_20261001.md").write_text("x")
    (tmp_path / "summary.md").write_text("x")
    assert latest_report_dates(tmp_path) == {"BRK-B": "20261012"}
