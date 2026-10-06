"""The point-in-time universe may only use data up to each month end."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from pit_universe import month_end_sessions, rank_month_ends, spans  # noqa: E402

CAL = pd.bdate_range("2020-01-01", "2020-06-15")


def _frame(close: float, volume: float, index=CAL) -> pd.DataFrame:
    return pd.DataFrame({"close": close, "volume": volume}, index=index)


def _rank(frames, **kw):
    kw.setdefault("min_sessions", 20)
    return rank_month_ends(frames, CAL, **kw)


def test_month_in_progress_is_not_ranked() -> None:
    ends = month_end_sessions(CAL)
    assert ends[-1] == pd.Timestamp("2020-05-29")


def test_ranks_by_dollar_volume_and_keeps_top_n() -> None:
    frames = {"BIG": _frame(10.0, 1e6), "MID": _frame(10.0, 1e5), "SMALL": _frame(10.0, 1e4)}
    members, eligible = _rank(frames, top_n=2)
    assert members[pd.Timestamp("2020-02-28")] == ["BIG", "MID"]
    assert eligible[pd.Timestamp("2020-02-28")] == 3


def test_needs_enough_history_at_the_date() -> None:
    late = _frame(10.0, 1e6, index=CAL[CAL >= "2020-03-02"])
    members, _ = _rank({"LATE": late}, top_n=5, min_sessions=30)
    assert "LATE" not in members[pd.Timestamp("2020-03-31")]   # 22 sessions by then
    assert "LATE" in members[pd.Timestamp("2020-04-30")]       # 43


def test_cheap_names_are_excluded_by_the_median_close_at_the_time() -> None:
    close = pd.Series(2.0, index=CAL)
    close[CAL >= "2020-03-02"] = 50.0          # becomes a $50 stock later
    frames = {"RISER": pd.DataFrame({"close": close, "volume": 1e6})}
    members, _ = _rank(frames, top_n=5)
    assert "RISER" not in members[pd.Timestamp("2020-01-31")]
    assert "RISER" in members[pd.Timestamp("2020-04-30")]


def test_a_name_that_stopped_trading_is_not_ranked() -> None:
    gone = _frame(10.0, 1e6, index=CAL[CAL <= "2020-03-10"])
    members, _ = _rank({"GONE": gone}, top_n=5)
    assert "GONE" in members[pd.Timestamp("2020-02-28")]
    assert "GONE" not in members[pd.Timestamp("2020-03-31")]


def test_no_future_data_enters_a_ranking() -> None:
    """Changing everything after a month end must not change that month's members."""
    rng = np.random.default_rng(0)
    frames = {f"S{i}": _frame(10.0, float(v)) for i, v in enumerate(rng.integers(1e3, 1e6, 8))}
    before, _ = _rank(frames, top_n=3)
    cut = pd.Timestamp("2020-03-31")
    altered = {s: f.assign(volume=np.where(f.index > cut, rng.integers(1, 1e9, len(f)), f["volume"]))
               for s, f in frames.items()}
    after, _ = _rank(altered, top_n=3)
    for end in before:
        if end <= cut:
            assert before[end] == after[end]


def test_consecutive_months_merge_into_one_span() -> None:
    ends = month_end_sessions(CAL)
    members = {e: ["AAA"] for e in ends}
    members[ends[2]] = []                      # out for one month
    out = spans(members, CAL)["AAA"]
    assert len(out) == 2
    assert out[0][0] == CAL[CAL > ends[0]][0]
    assert out[-1][1] == CAL[-1]               # last ranking carries to the data end
