"""Archive the generated valuation report under reports/YYYY/MM/.

Runs after the Claude step in the valuation workflow, which writes
valuation_report.md at the repo root.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

REPORT_PATH = Path("valuation_report.md")


def main() -> int:
    ticker = os.environ.get("TICKER", "").strip().upper()
    if not ticker:
        print("::error::TICKER environment variable is not set")
        return 1

    if not REPORT_PATH.is_file() or REPORT_PATH.stat().st_size == 0:
        print(f"::error::{REPORT_PATH} is missing or empty")
        return 1

    report = REPORT_PATH.read_text(encoding="utf-8")

    today = datetime.now()
    report_dir = Path("reports") / today.strftime("%Y") / today.strftime("%m")
    report_dir.mkdir(parents=True, exist_ok=True)

    destination = report_dir / f"{ticker}_{today.strftime('%Y%m%d')}.md"
    destination.write_text(report, encoding="utf-8")

    print(f"Report saved: {destination} ({len(report):,} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
