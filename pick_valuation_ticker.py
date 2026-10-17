"""Pick today's valuation ticker: holdings first, then whatever has gone longest without a report.

Replaces the day-number modulo rotation in daily-valuation.yml. The modulo scheme ignored what actually
happened in reports/: a manual run was not counted (the same name came round again days later), adding or
removing a line shifted every later position, and a failed day was skipped for a whole cycle. The A-share
repo (Macd-Qlib-Analyzer pick_valuation_stocks.py) replaced the same scheme for the same reasons.

Order (2026-10-17, the user chose "holdings first, then the existing list"):
    group 0  holdings (us_valuation_holdings.txt) with no report, or whose latest report is older than
             HOLDING_REFRESH_DAYS -- holdings are re-valued about monthly;
    group 1  everything else in either file.
Within a group: never-valued first, then the oldest latest report, then file order (holdings before the
rotation list). A report counts once it is archived as reports/YYYY/MM/<TICKER>_<YYYYMMDD>.md.

Usage:
    python pick_valuation_ticker.py            # prints one ticker
    python pick_valuation_ticker.py --show     # prints the whole queue with reasons
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent
HOLDINGS_PATH = BASE_DIR / "us_valuation_holdings.txt"
ROTATION_PATH = BASE_DIR / "us_valuation_tickers.txt"
REPORTS_DIR = BASE_DIR / "reports"
HOLDING_REFRESH_DAYS = 30
REPORT_NAME_RE = re.compile(r"^(?P<ticker>[A-Z][A-Z0-9.\-]*)_(?P<date>\d{8})\.md$")


def load_tickers(path: Path) -> list[str]:
    """First column of each non-comment line, upper-cased, de-duplicated, file order kept."""
    if not path.is_file():
        return []
    out: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ticker = line.split()[0].upper()
        if ticker not in out:
            out.append(ticker)
    return out


def latest_report_dates(reports_dir: Path) -> dict[str, str]:
    latest: dict[str, str] = {}
    if not reports_dir.is_dir():
        return latest
    for path in reports_dir.rglob("*.md"):
        m = REPORT_NAME_RE.match(path.name)
        if m and m.group("date") > latest.get(m.group("ticker"), ""):
            latest[m.group("ticker")] = m.group("date")
    return latest


def queue(holdings: list[str], rotation: list[str], latest: dict[str, str], today: date) -> list[tuple[str, str]]:
    names = holdings + [t for t in rotation if t not in holdings]
    held = set(holdings)

    def key(i: int):
        t = names[i]
        last = latest.get(t, "")
        stale = not last or (today - datetime.strptime(last, "%Y%m%d").date()).days > HOLDING_REFRESH_DAYS
        group = 0 if (t in held and stale) else 1
        return (group, last, i)

    out = []
    for i in sorted(range(len(names)), key=key):
        t = names[i]
        last = latest.get(t)
        tag = "holding" if t in held else "rotation"
        out.append((t, f"{tag}, {'never valued' if not last else 'last report ' + last}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    q = queue(load_tickers(HOLDINGS_PATH), load_tickers(ROTATION_PATH), latest_report_dates(REPORTS_DIR),
              date.today())
    if not q:
        print("no tickers listed", file=sys.stderr)
        return 1
    if args.show:
        for t, why in q:
            print(f"{t:8s} {why}")
        return 0
    print(q[0][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
