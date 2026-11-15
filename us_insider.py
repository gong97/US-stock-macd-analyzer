"""Recent open-market insider buying in S&P 500 companies, from SEC Form 4.

A weak reference for the daily report: shown, never scored. The evidence is
scripts/replicate_insider.py (Form 4, 2015-2026, broad universe): open-market
purchases by 10% owners and by directors or officers were followed by 10-day
outperformance (within-day percentile +0.0275, t 3.98; +0.0116, t 3.34; S&P
500 members' management buys +0.0134, t 2.52). Sells carried no information
in the US, so they are not shown.

Source: the EDGAR daily form index (one file per business day) lists every
Form 4 under its issuer. Filings whose issuer is an S&P 500 company are
fetched and their ownership XML parsed for transaction code P and the
reporting owner's role. The window is the last 10 EDGAR business days, the
tested holding period. A day's index appears after that evening's report has
run, so the list runs one business day behind.

SEC requires a User-Agent naming the requester with a contact address. It is
read from SEC_USER_AGENT and never stored in the repository; without it the
section says so instead of reporting "no buys". A fetch failure is likewise
reported as unavailable, never as an empty list. Parsed filings and past
indexes are cached under cache/insider_daily/, so a daily run only fetches
what is new.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path(
    os.environ.get("US_INSIDER_CACHE", Path(__file__).parent / "cache" / "insider_daily")
)
CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies"
    "/main/data/constituents.csv"
)
INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{y}/QTR{q}/form.{ymd}.idx"
ARCHIVE_URL = "https://www.sec.gov/Archives/{path}"

WINDOW_DAYS = 10        # EDGAR business days: the tested 10-day holding period
MAX_LOOKBACK = 21       # calendar days searched for those business days
MIN_INTERVAL = 0.12     # seconds between SEC requests (fair access allows 10 a second)
CONSTITUENTS_MAX_AGE = 30
KEEP_DAYS = 45          # cached filings older than this are pruned
MAX_ROWS = 15
ATTEMPTS = 4            # tries per SEC request
# A day's index is published that evening. A 404 for a day at least this many
# calendar days back is a holiday (or never coming), so it is cached like any
# other answer instead of being asked again on every run.
SETTLED_DAYS = 3

EVIDENCE = (
    "Tested 2015-2026 on SEC Form 4 (scripts/replicate_insider.py): after "
    "open-market buys by 10% owners and by directors or officers, the 10-day "
    "within-day percentile was +0.028 (t 3.98) and +0.012 (t 3.34); S&P 500 "
    "management buys +0.013 (t 2.52). Sells showed nothing. A weak reference: "
    "not part of any score. Forward review due 2027-04."
)

_INDEX_LINE = re.compile(
    r"^4\s+(?P<name>.+?)\s+(?P<cik>\d+)\s+(?P<date>\d{8})\s+(?P<path>edgar/data/\S+)\s*$"
)


# ---------------------------------------------------------------- SEC access

class _Sec:
    """Polite SEC client: declared User-Agent, spacing between requests, retries."""

    def __init__(self, agent: str):
        import requests

        self._requests = requests
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": agent, "Accept-Encoding": "gzip, deflate"})
        self.last = 0.0
        self.count = 0

    def get(self, url: str) -> str | None:
        """Text at url; None on 404. Raises after repeated failures."""
        error: Exception | None = None
        for attempt in range(ATTEMPTS):
            wait = MIN_INTERVAL - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.count += 1
            try:
                response = self.session.get(url, timeout=30)
            except self._requests.RequestException as exc:
                error = exc
            else:
                if response.status_code == 200:
                    return response.text
                # A missing file comes back as 404 or as S3's XML AccessDenied (403):
                # a day whose index is not published yet, or never will be.
                kind = response.headers.get("Content-Type", "")
                if response.status_code == 404 or (response.status_code == 403 and "xml" in kind):
                    return None
                if response.status_code == 403:  # SEC's HTML block page: retrying will not help
                    raise RuntimeError("SEC refused the request (HTTP 403 block page): check SEC_USER_AGENT")
                error = RuntimeError(f"HTTP {response.status_code}")
            if attempt < ATTEMPTS - 1:  # no point waiting after the last try
                time.sleep(2 ** attempt)
        raise RuntimeError(f"SEC request failed for {url}: {error}")


# ---------------------------------------------------------------- parsing

def parse_index(text: str) -> list[dict]:
    """Form 4 rows of an EDGAR daily form index: issuer or owner CIK, date, path."""
    rows = []
    for line in text.splitlines():
        match = _INDEX_LINE.match(line)
        if match:
            rows.append({
                "cik": int(match["cik"]),
                "date": match["date"],
                "path": match["path"],
            })
    return rows


def _flag(node: ET.Element | None, tag: str) -> bool:
    value = (node.findtext(tag) if node is not None else None) or ""
    return value.strip().lower() in ("1", "true")


def _number(node: ET.Element, path: str) -> float:
    try:
        return float((node.findtext(path) or "").strip())
    except ValueError:
        return 0.0


def parse_form4(text: str) -> dict | None:
    """Issuer, reporting owners and open-market purchases from a Form 4 submission."""
    start = text.find("<ownershipDocument")
    end = text.find("</ownershipDocument>")
    if start < 0 or end < 0:
        return None
    try:
        doc = ET.fromstring(text[start:end + len("</ownershipDocument>")])
    except ET.ParseError:
        return None
    if (doc.findtext("documentType") or "").strip() != "4":
        return None
    owners = []
    for owner in doc.findall("reportingOwner"):
        rel = owner.find("reportingOwnerRelationship")
        owners.append({
            "name": (owner.findtext("reportingOwnerId/rptOwnerName") or "").strip(),
            "director": _flag(rel, "isDirector"),
            "officer": _flag(rel, "isOfficer"),
            "ten_pct": _flag(rel, "isTenPercentOwner"),
            "title": ((rel.findtext("officerTitle") if rel is not None else "") or "").strip(),
        })
    buys = []
    for tx in doc.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = (tx.findtext("transactionCoding/transactionCode") or "").strip()
        acquired = (tx.findtext("transactionAmounts/transactionAcquiredDisposedCode/value") or "").strip()
        if code != "P" or acquired != "A":
            continue
        buys.append({
            "date": (tx.findtext("transactionDate/value") or "").strip()[:10],
            "shares": _number(tx, "transactionAmounts/transactionShares/value"),
            "price": _number(tx, "transactionAmounts/transactionPricePerShare/value"),
        })
    return {
        "issuer_cik": int((doc.findtext("issuer/issuerCik") or "0").strip() or 0),
        "symbol": (doc.findtext("issuer/issuerTradingSymbol") or "").strip().upper(),
        "owners": owners,
        "buys": buys,
    }


def _role(owner: dict) -> str | None:
    """The tested roles only: director, officer (by title when given), 10% owner."""
    if owner["officer"]:
        return owner["title"] or "Officer"
    if owner["director"]:
        return "Director"
    if owner["ten_pct"]:
        return "10% owner"
    return None


def aggregate(filings: list[dict], issuers: dict[int, tuple[str, str]]) -> list[dict]:
    """One row per S&P 500 issuer with open-market buys, largest total value first."""
    by_issuer: dict[int, dict] = {}
    for f in filings:
        if not f or not f.get("buys") or f.get("issuer_cik") not in issuers:
            continue
        roles = [r for r in (_role(o) for o in f["owners"]) if r]
        if not roles:
            continue
        ticker, name = issuers[f["issuer_cik"]]
        row = by_issuer.setdefault(f["issuer_cik"], {
            "ticker": ticker, "name": name, "value": 0.0, "filings": 0,
            "insiders": [], "roles": [], "first_filed": f["filed"], "last_filed": f["filed"],
        })
        row["value"] += sum(b["shares"] * b["price"] for b in f["buys"])
        row["filings"] += 1
        for owner in f["owners"]:
            if owner["name"] and owner["name"] not in row["insiders"]:
                row["insiders"].append(owner["name"])
        for role in roles:
            if role not in row["roles"]:
                row["roles"].append(role)
        row["first_filed"] = min(row["first_filed"], f["filed"])
        row["last_filed"] = max(row["last_filed"], f["filed"])
    return sorted(by_issuer.values(), key=lambda r: r["value"], reverse=True)


# ---------------------------------------------------------------- data

def _sp500_issuers() -> dict[int, tuple[str, str]]:
    """{CIK: (ticker, name)} from the constituents list, cached for a month."""
    import pandas as pd

    path = CACHE_DIR.parent / "sp500_constituents.csv"
    fresh = path.is_file() and (
        datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    ) < timedelta(days=CONSTITUENTS_MAX_AGE)
    if fresh:
        frame = pd.read_csv(path)
    else:
        frame = pd.read_csv(CONSTITUENTS_URL)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    out = {}
    for _, row in frame.iterrows():
        try:
            out[int(row["CIK"])] = (str(row["Symbol"]).strip().replace(".", "-"), str(row["Security"]).strip())
        except (TypeError, ValueError):
            continue
    if len(out) < 400:
        raise RuntimeError(f"only {len(out)} S&P 500 issuers with a CIK")
    return out


def _index_rows(sec: _Sec, day: date, today: date) -> list[dict] | None:
    """Form 4 rows for one day; None when EDGAR has no index (holiday, or not yet published).

    A missing index for a settled day (SETTLED_DAYS or more back) is cached as
    null; a recent one is asked again next run, since it may just be late.
    """
    cache = CACHE_DIR / "index" / f"{day:%Y%m%d}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    text = sec.get(INDEX_URL.format(y=day.year, q=(day.month - 1) // 3 + 1, ymd=f"{day:%Y%m%d}"))
    if text is None:
        if (today - day).days >= SETTLED_DAYS:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text("null", encoding="utf-8")
        return None
    rows = parse_index(text)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _filing(sec: _Sec, path: str, filed: str) -> dict | None:
    accession = Path(path).stem
    cache = CACHE_DIR / "filings" / f"{accession}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    text = sec.get(ARCHIVE_URL.format(path=path))
    parsed = parse_form4(text) if text else None
    record = {**parsed, "filed": filed, "accession": accession} if parsed else {"filed": filed, "buys": []}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(record), encoding="utf-8")
    return record


def _prune(today: date) -> None:
    cutoff = (today - timedelta(days=KEEP_DAYS)).strftime("%Y%m%d")
    for sub, key in (("filings", "filed"), ("index", None)):
        folder = CACHE_DIR / sub
        if not folder.is_dir():
            continue
        for file in folder.glob("*.json"):
            try:
                stamp = file.stem if key is None else json.loads(file.read_text(encoding="utf-8")).get(key, "")
                if stamp and stamp < cutoff:
                    file.unlink()
            except (OSError, ValueError):
                continue


def recent_insider_buys(today: date | None = None) -> dict:
    """Open-market insider buys at S&P 500 companies over the last WINDOW_DAYS EDGAR days.

    Returns {"status": "ok" | "no_agent" | "failed", "items": [...], ...}. Never raises.
    """
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in agent:
        return {"status": "no_agent", "items": []}
    today = today or datetime.now(timezone.utc).date()
    try:
        issuers = _sp500_issuers()
        sec = _Sec(agent)
        days: list[date] = []
        rows: list[dict] = []
        for back in range(MAX_LOOKBACK):
            day = today - timedelta(days=back)
            if day.weekday() >= 5:
                continue
            found = _index_rows(sec, day, today)
            if found is None:
                continue
            days.append(day)
            rows.extend(r for r in found if r["cik"] in issuers)
            if len(days) == WINDOW_DAYS:
                break
        if not days:
            raise RuntimeError("no EDGAR daily index found")
        paths = {r["path"]: r["date"] for r in rows}
        filings = [_filing(sec, path, filed) for path, filed in sorted(paths.items())]
        _prune(today)
        items = aggregate(filings, issuers)
        return {
            "status": "ok",
            "items": items,
            "window": [f"{min(days):%Y-%m-%d}", f"{max(days):%Y-%m-%d}"],
            "filings": len(paths),
            "requests": sec.count,
        }
    except Exception as exc:  # the report must go out; the section says why it is missing
        logger.warning("insider buying: %s", exc)
        return {"status": "failed", "items": [], "error": str(exc)[:200]}


def format_value(value: float) -> str:
    if value >= 1e6:
        return f"${value / 1e6:,.1f}M"
    if value >= 1e3:
        return f"${value / 1e3:,.0f}K"
    return f"${value:,.0f}"


def format_insider_lines(insider: dict | None) -> list[str]:
    """Plain-text version of the section."""
    if not insider:
        return []
    lines = ["=== Recent Insider Buying (weak reference) ==="]
    status = insider.get("status")
    if status == "no_agent":
        lines.append("  Not fetched: SEC_USER_AGENT is not set.")
    elif status == "failed":
        lines.append(f"  Unavailable today ({insider.get('error', 'unknown error')}). Not the same as no buying.")
    elif not insider.get("items"):
        window = insider.get("window") or ["?", "?"]
        lines.append(f"  No open-market buys by S&P 500 insiders, {window[0]} ~ {window[1]}.")
    else:
        window = insider["window"]
        lines.append(f"  S&P 500, Form 4 filed {window[0]} ~ {window[1]}, largest first:")
        for row in insider["items"][:MAX_ROWS]:
            lines.append(
                f"  {row['ticker']:6s} {format_value(row['value']):>9s}  {', '.join(row['roles'])}"
                f"  (last filed {row['last_filed'][:4]}-{row['last_filed'][4:6]}-{row['last_filed'][6:]})"
            )
        extra = len(insider["items"]) - MAX_ROWS
        if extra > 0:
            lines.append(f"  ... and {extra} more")
    lines.append(f"  {EVIDENCE}")
    lines.append("")
    return lines


def main() -> int:
    """Write the current list as JSON (the daily_stock_analysis feed); see .github/workflows/daily-report.yml."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--json", required=True, help="output path")
    args = ap.parse_args()
    result = recent_insider_buys()
    result["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["evidence"] = EVIDENCE
    try:  # the covered universe, so a reader can tell "no buys" from "not covered"
        result["universe"] = sorted(t for t, _ in _sp500_issuers().values())
    except Exception as exc:
        logger.warning("insider feed: no universe list: %s", exc)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: status {result['status']}, {len(result['items'])} issuers")
    # A failed fetch is still published: the reader then shows "unavailable" instead of a stale list.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
