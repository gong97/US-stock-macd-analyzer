r"""Point-in-time broad universe: instruments/broad_pit.txt for pit-universe-retest.

Why
---
`broad` ranks today's listings by their last 250 days of dollar volume and
keeps their whole history, so the universe for 2016 is decided by 2025-26
liquidity (docs/research-workflow.md 4.11). This rebuilds it the way it
could have been chosen at the time. The definition is the one registered in
research_ledger.jsonl (pit-universe-retest), written before anything ran:

    At each month end, every symbol with >= 250 sessions of data to that date,
    median close of those 250 sessions >= $5, ranked by their median dollar
    volume (close * volume), top 3000. Membership holds for the next month.

Implementation choices the registration does not spell out (made before any
model was trained on the result):

  * "To that date" means the symbol traded within the last 5 sessions before
    the month end; a name halted or gone for longer is not ranked.
  * The month in progress at the data end is not ranked; the last complete
    month's ranking carries to the data end.
  * Benchmarks (SPY / QQQ / IWM) are never ranked, as in rank_by_liquidity.

What it cannot fix: the input is today's listings (yfinance has no delisted
names), so survivorship stays. Early months may have fewer than 3000 eligible
names for the same reason; the summary reports how many.

Input is the CSV directory written by
    us_qlib_data.py --steps all --universe broad --top-n 0 --market-name all_listed
and the output goes next to that build's instruments.

Usage
-----
    .\.venv\Scripts\python.exe scripts\pit_universe.py ^
        --source-dir %USERPROFILE%\.qlib\stock_data\us_source_all ^
        --qlib-dir %USERPROFILE%\.qlib\qlib_data\us_data_pit
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from us_qlib_data import BENCHMARKS  # noqa: E402

logger = logging.getLogger(__name__)

TOP_N = 3000
MIN_SESSIONS = 250
MIN_PRICE = 5.0
STALE_SESSIONS = 5


def month_end_sessions(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each complete month (the month in progress is dropped)."""
    s = pd.Series(calendar, index=calendar)
    ends = pd.DatetimeIndex(s.groupby(calendar.to_period("M")).max().values)
    return ends[:-1]


def rank_month_ends(
    frames: dict[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    top_n: int = TOP_N,
    min_sessions: int = MIN_SESSIONS,
    min_price: float = MIN_PRICE,
    stale: int = STALE_SESSIONS,
) -> tuple[dict[pd.Timestamp, list[str]], dict[pd.Timestamp, int]]:
    """{month end: members for the next month}, {month end: eligible count}."""
    ends = month_end_sessions(calendar)
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    dv = {}
    for symbol, f in frames.items():
        close, volume = f["close"], f["volume"]
        med_close = close.rolling(min_sessions, min_periods=min_sessions).median()
        med_dv = (close * volume).rolling(min_sessions, min_periods=min_sessions).median()
        ok = med_close >= min_price
        # Value as of each month end: the symbol's last session on or before it,
        # if that session is recent enough to count as still trading.
        last = pd.Series(f.index, index=f.index).reindex(ends, method="ffill")
        fresh = last.notna() & ((pos.reindex(ends).values - pos.reindex(last.fillna(ends[0])).values) <= stale)
        value = med_dv.where(ok).reindex(ends, method="ffill").where(fresh.values)
        dv[symbol] = value
    table = pd.DataFrame(dv)
    members, eligible = {}, {}
    for end, row in table.iterrows():
        row = row.dropna()
        row = row[row > 0]
        eligible[end] = len(row)
        members[end] = row.sort_values(ascending=False).index[:top_n].tolist()
    return members, eligible


def spans(members: dict[pd.Timestamp, list[str]], calendar: pd.DatetimeIndex) -> dict[str, list[tuple]]:
    """Membership after each month end through the next month end (or the data end)."""
    ends = sorted(members)
    out: dict[str, list[list]] = {}
    for i, end in enumerate(ends):
        stop = ends[i + 1] if i + 1 < len(ends) else calendar[-1]
        days = calendar[(calendar > end) & (calendar <= stop)]
        if len(days) == 0:
            continue
        first, last = days[0], days[-1]
        for symbol in members[end]:
            runs = out.setdefault(symbol, [])
            # Extend the run when this month follows straight on from the last.
            if runs and calendar.get_loc(runs[-1][1]) + 1 == calendar.get_loc(first):
                runs[-1][1] = last
            else:
                runs.append([first, last])
    return {s: [tuple(r) for r in runs] for s, runs in out.items()}


def load_frames(source_dir: Path) -> dict[str, pd.DataFrame]:
    benchmarks = {t for t, _ in BENCHMARKS}
    frames = {}
    for path in sorted(source_dir.glob("*.csv")):
        if path.stem in benchmarks:
            continue
        f = pd.read_csv(path, usecols=["date", "close", "volume"], parse_dates=["date"]).set_index("date")
        f = f.dropna(subset=["close"]).sort_index()
        if len(f):
            frames[path.stem] = f
    return frames


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--qlib-dir", required=True)
    ap.add_argument("--today-list", default=str(REPO / "docs" / "forward_universe_broad_20261005.txt"))
    ap.add_argument("--summary", default=str(REPO / "docs" / "pit_universe_summary.json"),
                    help="where to write the summary; empty to skip (the weekly task)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    source = Path(args.source_dir)
    calendar = pd.DatetimeIndex(pd.read_csv(source / "SPY.csv", usecols=["date"], parse_dates=["date"])["date"])
    frames = load_frames(source)
    logger.info("%d symbols, %d sessions %s ~ %s", len(frames), len(calendar),
                calendar[0].date(), calendar[-1].date())

    members, eligible = rank_month_ends(frames, calendar)
    runs = spans(members, calendar)
    lines = [f"{s}\t{a.date()}\t{b.date()}" for s in sorted(runs) for a, b in runs[s]]
    out = Path(args.qlib_dir) / "instruments" / "broad_pit.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote %s: %d symbols, %d spans", out, len(runs), len(lines))

    if not args.summary:
        return 0

    # Reported, not used to decide (registered): how different the universes are.
    today ={s.strip() for s in Path(args.today_list).read_text(encoding="utf-8").splitlines() if s.strip()}
    test = calendar[(calendar >= "2022-01-01") & (calendar <= "2026-08-11")]
    pit_days = today_days = both = 0
    for end, names in members.items():
        nxt = [e for e in members if e > end]
        stop = min(nxt) if nxt else calendar[-1]
        n = int(((test > end) & (test <= stop)).sum())
        if not n:
            continue
        s = set(names)
        pit_days += n * len(s)
        today_days += n * len(today)
        both += n * len(s & today)
    by_year = {}
    for end, n in eligible.items():
        by_year.setdefault(end.year, []).append(n)
    summary = {
        "symbols_ranked": len(frames),
        "month_ends": len(members),
        "first_membership_month_end": str(min(members).date()),
        "eligible_per_month_by_year": {y: [min(v), max(v)] for y, v in sorted(by_year.items())},
        "months_with_fewer_than_top_n_eligible": sum(1 for n in eligible.values() if n < TOP_N),
        "test_period": ["2022-01-01", "2026-08-11"],
        "share_of_pit_stock_days_not_in_today_broad": round(1 - both / pit_days, 4) if pit_days else None,
        "share_of_today_broad_stock_days_not_in_pit": round(1 - both / today_days, 4) if today_days else None,
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("summary: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
