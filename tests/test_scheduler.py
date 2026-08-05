import threading

import pytest

from us_macd_webapp import _parse_schedule_time, run_scheduler


def test_parse_schedule_time_invalid_range_raises() -> None:
    with pytest.raises(ValueError, match="valid time"):
        _parse_schedule_time("24:00")


def test_parse_schedule_time_invalid_format_raises() -> None:
    with pytest.raises(ValueError, match="HH:MM"):
        _parse_schedule_time("0900")


def test_run_scheduler_invalid_timezone_raises() -> None:
    stop_event = threading.Event()
    with pytest.raises(ValueError, match="Invalid timezone"):
        run_scheduler(stop_event, "09:30", "Invalid/Timezone", False)
