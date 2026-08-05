from datetime import datetime, date, time
from zoneinfo import ZoneInfo

from us_macd_webapp import get_market_status, is_us_market_holiday


def test_is_us_market_holiday_fixed_observed_on_monday() -> None:
    assert is_us_market_holiday(date(2022, 6, 20)) is True


def test_is_us_market_holiday_good_friday() -> None:
    assert is_us_market_holiday(date(2024, 3, 29)) is True


def test_get_market_status_weekend_is_closed() -> None:
    dt = datetime(2024, 6, 1, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    assert get_market_status(dt) == "market_closed"


def test_get_market_status_holiday_is_closed() -> None:
    dt = datetime(2024, 7, 4, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    assert get_market_status(dt) == "market_closed"


def test_get_market_status_pre_market() -> None:
    dt = datetime(2024, 6, 3, 8, 0, tzinfo=ZoneInfo("America/New_York"))
    assert get_market_status(dt) == "pre_market"


def test_get_market_status_regular_session() -> None:
    dt = datetime(2024, 6, 3, 10, 0, tzinfo=ZoneInfo("America/New_York"))
    assert get_market_status(dt) == "regular_session"


def test_get_market_status_after_hours() -> None:
    dt = datetime(2024, 6, 3, 17, 0, tzinfo=ZoneInfo("America/New_York"))
    assert get_market_status(dt) == "after_hours"


def test_get_market_status_naive_datetime_is_treated_as_et() -> None:
    dt = datetime(2024, 6, 3, 10, 0)
    assert get_market_status(dt) == "regular_session"
