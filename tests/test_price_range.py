"""All-time range per ticker (us_price_range.py) and where it shows in the report."""

import pandas as pd

from us_email_render import render_ticker_row_html
from us_price_range import all_time_range, format_range


def _monthly():
    idx = pd.to_datetime(["1985-01-01", "1990-06-01", "2021-02-01", "2026-10-01"])
    return pd.DataFrame({"High": [0.06, 1.5, 345.0, 340.0], "Low": [0.0495, 1.0, 300.0, 330.0]}, index=idx)


def test_range_reads_adjusted_monthly_extremes():
    r = all_time_range("AAPL", history=lambda t: _monthly())
    assert r == {"high": 345.0, "high_month": "2021-02", "low": 0.0495, "low_month": "1985-01", "since": "1985-01"}
    assert format_range(r) == "All-time 0.0495 (1985-01) ~ 345.00 (2021-02)"


def test_failed_fetch_shows_nothing():
    def boom(t):
        raise RuntimeError("no data")
    assert all_time_range("X", history=boom) is None
    assert format_range(None) == ""


def test_row_leads_with_close_and_range():
    html = render_ticker_row_html({"ticker": "AAPL", "name": "Apple", "close": 343.46,
                                   "all_time": "All-time 0.0495 (1985-01) ~ 345.00 (2021-02)", "signal": "-"})
    assert "Close 343.46 | All-time 0.0495 (1985-01) ~ 345.00 (2021-02) | MACD (reference only)" in html
