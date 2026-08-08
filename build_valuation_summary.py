"""Scan reports/**/*.md and build reports/summary.md.

Extracts the blended valuation table from each archived report and collates
them into one index sorted most-undervalued first, so the accumulated reports
answer "what looks cheap right now" without reopening each file.

The parser depends on the row labels in SKILL.md's blended valuation table
("Blended valuation", "Current price", "Implied upside"). Changing those labels
there without changing them here silently drops rows from the summary.

Usage:
    python build_valuation_summary.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

REPORTS_DIR = Path(__file__).parent / "reports"
OUTPUT_PATH = REPORTS_DIR / "summary.md"

# "# Apple Inc. (AAPL) Valuation Analysis" -> name + ticker
TITLE_RE = re.compile(r"^#\s*(?P<name>.+?)\s*[（(](?P<inner>[^)）]*)[)）]")
TICKER_IN_TITLE_RE = re.compile(r"\b(?P<ticker>[A-Z]{1,5}(?:-[A-Z]{1,2})?)\b")

VALUATION_DATE_RE = re.compile(
    r"[Vv]aluation date[^\d]{0,12}(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})"
)
CONFIDENCE_RE = re.compile(r"[Cc]onfidence[:：]\s*\**\s*(?P<confidence>High|Medium|Low)")

_SEPARATOR_ROW_RE = re.compile(r"^\|[\s:|-]+\|$")

# Implied upside is free text in practice: "+11.2%", "-9% (base case)",
# "approx -43%", "-13% to -18%". Sorting needs a number, so pull the
# percentages out and average a range.
_PERCENT_RE = re.compile(r"[+\-−–—]?\s*\d+(?:\.\d+)?\s*%")
_FLAT_WORDS = ("flat", "fairly valued", "fair value", "in line")


def parse_implied_upside(raw: str) -> float | None:
    """Parse an implied-upside cell into a float percentage.

    Returns None when nothing numeric is present, which sorts last.
    """
    if not raw:
        return None

    text = (
        raw.replace("−", "-").replace("–", "-").replace("＋", "+").replace("％", "%")
    )

    matches = _PERCENT_RE.findall(text)
    if not matches:
        # A dash placeholder is not the same claim as "fairly valued".
        return 0.0 if any(word in text.lower() for word in _FLAT_WORDS) else None

    values = []
    for match in matches:
        try:
            values.append(float(match.replace(" ", "").rstrip("%")))
        except ValueError:
            continue

    if not values:
        return None

    # A range like "-13% to -18%" collapses to its midpoint for ordering.
    return sum(values) / len(values)


def _clean_cell(cell: str) -> str:
    return cell.strip().strip("*").strip()


def _parse_table_row(line: str) -> list[str]:
    return [_clean_cell(c) for c in line.strip().strip("|").split("|")]


def _extract_tables(lines: list[str]) -> list[list[list[str]]]:
    """Group runs of consecutive Markdown table lines into separate tables."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            if _SEPARATOR_ROW_RE.match(stripped):
                continue
            current.append(_parse_table_row(stripped))
        elif current:
            tables.append(current)
            current = []

    if current:
        tables.append(current)
    return tables


def parse_report(path: Path) -> dict | None:
    """Extract the summary fields from one archived report."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    name = ""
    ticker = ""
    if lines:
        title_match = TITLE_RE.search(lines[0])
        if title_match:
            name = title_match.group("name").strip()
            ticker_match = TICKER_IN_TITLE_RE.search(title_match.group("inner"))
            if ticker_match:
                ticker = ticker_match.group("ticker").upper()

    # The filename is the most reliable fallback: save_valuation_report.py
    # always writes TICKER_YYYYMMDD.md.
    if not ticker:
        ticker = path.stem.split("_")[0].upper()

    date_match = VALUATION_DATE_RE.search(text)
    valuation_date = (
        f"{date_match.group('y')}-{int(date_match.group('m')):02d}"
        f"-{int(date_match.group('d')):02d}"
        if date_match
        else ""
    )

    confidence_match = CONFIDENCE_RE.search(text)
    confidence = confidence_match.group("confidence") if confidence_match else ""

    # Locate the table containing the "Blended valuation" row, and read the
    # other cells only from that same table -- other tables in the report
    # reuse labels like "Current price".
    bear = base = bull = current_price = implied_upside = ""

    for table in _extract_tables(lines):
        row_by_label = {row[0]: row for row in table if row}

        blended = next(
            (row for label, row in row_by_label.items()
             if label.lower().startswith("blended")),
            None,
        )
        if not blended:
            continue

        if len(blended) >= 4:
            bear, base, bull = blended[1], blended[2], blended[3]

        price_row = next(
            (row for label, row in row_by_label.items()
             if label.lower().startswith("current price")),
            None,
        )
        if price_row and len(price_row) >= 3:
            current_price = price_row[2]

        upside_row = next(
            (row for label, row in row_by_label.items()
             if label.lower().startswith("implied upside")),
            None,
        )
        if upside_row and len(upside_row) >= 3:
            implied_upside = upside_row[2]

        break

    if not any((bear, base, bull, current_price, implied_upside)):
        return None

    return {
        "ticker": ticker,
        "name": name,
        "path": path,
        "valuation_date": valuation_date,
        "confidence": confidence,
        "bear": bear,
        "base": base,
        "bull": bull,
        "current_price": current_price,
        "implied_upside": implied_upside,
        "upside_value": parse_implied_upside(implied_upside),
    }


def collect_latest_reports() -> list[dict]:
    """Parse every report, keeping only the newest per ticker."""
    if not REPORTS_DIR.is_dir():
        return []

    latest: dict[str, dict] = {}

    for path in sorted(REPORTS_DIR.rglob("*.md")):
        if path.name == "summary.md":
            continue

        try:
            parsed = parse_report(path)
        except Exception as exc:
            print(f"  skipped {path.name}: {exc}")
            continue

        if not parsed:
            continue

        existing = latest.get(parsed["ticker"])
        # Filenames end in YYYYMMDD, so a plain string compare orders them.
        if existing is None or path.stem > existing["path"].stem:
            latest[parsed["ticker"]] = parsed

    return list(latest.values())


def build_summary(entries: list[dict]) -> str:
    """Render the collated index, most undervalued first."""
    from datetime import datetime

    lines = [
        "# Valuation Summary",
        "",
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
        f"{len(entries)} ticker(s), latest report each",
        "",
        "Sorted by implied upside, most undervalued first. Entries with no "
        "parseable upside sort last.",
        "",
        "| Ticker | Company | Date | Bear | Base | Bull | Price | Implied upside | Confidence |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]

    def sort_key(entry: dict) -> tuple:
        value = entry.get("upside_value")
        # None sorts last regardless of direction.
        return (0, -value) if value is not None else (1, 0)

    for entry in sorted(entries, key=sort_key):
        lines.append(
            f"| {entry['ticker']} | {entry['name']} | {entry['valuation_date']} "
            f"| {entry['bear']} | {entry['base']} | {entry['bull']} "
            f"| {entry['current_price']} | {entry['implied_upside']} "
            f"| {entry['confidence']} |"
        )

    lines.extend([
        "",
        "> Research framework only, not investment advice. Each row reflects "
        "the report as of its valuation date and is not updated for later "
        "price moves.",
        "",
    ])

    return "\n".join(lines)


def main() -> int:
    entries = collect_latest_reports()

    if not entries:
        print("No parseable reports found; summary not written.")
        return 0

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(build_summary(entries), encoding="utf-8")

    print(f"Summary written: {OUTPUT_PATH} ({len(entries)} tickers)")
    for entry in entries:
        upside = entry.get("upside_value")
        shown = f"{upside:+.1f}%" if upside is not None else "n/a"
        print(f"  {entry['ticker']:6} {shown:>8}  {entry['valuation_date']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
