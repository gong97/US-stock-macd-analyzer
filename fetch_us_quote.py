"""Fetch a live quote and fundamentals snapshot for one US ticker.

Writes the result to GITHUB_OUTPUT so the valuation workflow can inject it into
the Claude prompt as authoritative data. Without this the report's "current
price" depends entirely on web_search, which returns whatever a search engine
last indexed -- not necessarily the latest close.

The A-share equivalent needed a three-source fallback chain (Tencent -> Sina ->
Eastmoney) because Eastmoney rejects requests from GitHub's Azure IP ranges and
pulling one quote meant downloading the whole market. yfinance has neither
problem, so a single source with retries is enough here.

Beyond price, this also emits valuation multiples, share count, and
institutional ownership -- all things the report would otherwise have to
search for, and all things a search is likely to get subtly stale.

Usage:
    python fetch_us_quote.py --ticker AAPL
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def _fmt(value, spec: str = "") -> str:
    """Format a value, returning '' for anything missing or non-numeric."""
    if value is None:
        return ""
    try:
        if spec:
            return format(float(value), spec)
        return str(value)
    except (TypeError, ValueError):
        return ""


def _millions(value) -> str:
    """Convert a raw dollar figure to USD millions."""
    if value is None:
        return ""
    try:
        return f"{float(value) / 1e6:.1f}"
    except (TypeError, ValueError):
        return ""


def _unix_to_date(value) -> str:
    """Render a Unix timestamp as YYYY-MM-DD.

    yfinance returns fiscal period ends as epoch seconds. Passed through raw
    they reach the prompt as a ten-digit integer, which is worse than useless
    for a field the report prints verbatim.
    """
    if value is None:
        return ""
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return ""


def fetch_quote(ticker: str, retries: int = 3) -> dict:
    """Return a snapshot dict for *ticker*, or raise after exhausting retries."""
    import time

    import yfinance as yf

    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            handle = yf.Ticker(ticker)
            info = handle.info or {}

            # A valid equity always has a price. Its absence means the symbol
            # is wrong or the response was empty, both worth retrying.
            price = (
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or info.get("previousClose")
            )
            if price is None:
                raise ValueError(f"no price in response for {ticker}")

            previous_close = info.get("previousClose")
            pct_change = None
            if previous_close:
                pct_change = (float(price) - float(previous_close)) / float(previous_close) * 100

            return {
                "ticker": ticker.upper(),
                "name": info.get("longName") or info.get("shortName") or "",
                "price": _fmt(price, ".2f"),
                "pct_change": _fmt(pct_change, "+.2f"),
                "currency": info.get("currency", "USD"),
                "exchange": info.get("fullExchangeName") or info.get("exchange") or "",
                "sector": info.get("sector") or "",
                "industry": info.get("industry") or "",
                # Multiples
                "pe_ttm": _fmt(info.get("trailingPE"), ".2f"),
                "pe_forward": _fmt(info.get("forwardPE"), ".2f"),
                "pb": _fmt(info.get("priceToBook"), ".2f"),
                "ev_ebitda": _fmt(info.get("enterpriseToEbitda"), ".2f"),
                "ev_revenue": _fmt(info.get("enterpriseToRevenue"), ".2f"),
                "peg": _fmt(info.get("pegRatio"), ".2f"),
                # yfinance already returns this as a percentage (0.34 = 0.34%),
                # unlike the other ratio fields which are fractions.
                "dividend_yield": _fmt(info.get("dividendYield"), ".2f"),
                # Size, in USD millions to match the DCF script's unit
                "market_cap_m": _millions(info.get("marketCap")),
                "enterprise_value_m": _millions(info.get("enterpriseValue")),
                # A raw share count, not a dollar figure, so it divides by 1e6
                # directly rather than going through _millions().
                "shares_outstanding_m": _fmt(
                    (info.get("sharesOutstanding") / 1e6)
                    if info.get("sharesOutstanding")
                    else None,
                    ".1f",
                ),
                "total_cash_m": _millions(info.get("totalCash")),
                "total_debt_m": _millions(info.get("totalDebt")),
                "revenue_ttm_m": _millions(info.get("totalRevenue")),
                "ebitda_m": _millions(info.get("ebitda")),
                "free_cashflow_m": _millions(info.get("freeCashflow")),
                "operating_cashflow_m": _millions(info.get("operatingCashflow")),
                # Margins and returns
                "profit_margin": _fmt(
                    (info.get("profitMargins") or 0) * 100 if info.get("profitMargins") else None,
                    ".2f",
                ),
                "operating_margin": _fmt(
                    (info.get("operatingMargins") or 0) * 100
                    if info.get("operatingMargins")
                    else None,
                    ".2f",
                ),
                "roe": _fmt(
                    (info.get("returnOnEquity") or 0) * 100
                    if info.get("returnOnEquity")
                    else None,
                    ".2f",
                ),
                "beta": _fmt(info.get("beta"), ".2f"),
                # Ownership and positioning
                "held_by_institutions": _fmt(
                    (info.get("heldPercentInstitutions") or 0) * 100
                    if info.get("heldPercentInstitutions")
                    else None,
                    ".1f",
                ),
                "held_by_insiders": _fmt(
                    (info.get("heldPercentInsiders") or 0) * 100
                    if info.get("heldPercentInsiders")
                    else None,
                    ".1f",
                ),
                "short_percent_float": _fmt(
                    (info.get("shortPercentOfFloat") or 0) * 100
                    if info.get("shortPercentOfFloat")
                    else None,
                    ".1f",
                ),
                # Context
                "fifty_two_week_high": _fmt(info.get("fiftyTwoWeekHigh"), ".2f"),
                "fifty_two_week_low": _fmt(info.get("fiftyTwoWeekLow"), ".2f"),
                "fiscal_year_end": _unix_to_date(info.get("lastFiscalYearEnd")),
                "source": "yfinance",
                "fetch_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }

        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)

    raise RuntimeError(f"failed to fetch {ticker} after {retries} attempts: {last_error}")


def fetch_top_holders(ticker: str, limit: int = 10) -> list[dict]:
    """Return the largest institutional holders from the latest 13F filings.

    13F reports share counts at quarter end, not purchase prices, so this shows
    positioning and flow only. Any "average cost" derived from it would be
    invented -- see the note in SKILL.md Step 4.5.

    Failure is non-fatal: ownership is useful context, not a prerequisite.
    """
    try:
        import yfinance as yf

        holders = yf.Ticker(ticker).institutional_holders
        if holders is None or holders.empty:
            return []

        rows = []
        for _, row in holders.head(limit).iterrows():
            rows.append({
                "holder": str(row.get("Holder", "")),
                "shares": _fmt(row.get("Shares"), ".0f"),
                "date_reported": str(row.get("Date Reported", ""))[:10],
                "pct_out": _fmt(
                    (row.get("pctHeld") or 0) * 100 if row.get("pctHeld") else None,
                    ".2f",
                ),
                "value": _fmt(row.get("Value"), ".0f"),
            })
        return rows

    except Exception as exc:
        print(f"::warning::institutional holders unavailable for {ticker}: {exc}")
        return []


def write_github_output(payload: dict) -> None:
    """Append key=value lines to GITHUB_OUTPUT when running under Actions."""
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return

    with open(output_path, "a", encoding="utf-8") as handle:
        for key, value in payload.items():
            # Values are short scalars; newlines would corrupt the format.
            clean = str(value).replace("\n", " ").replace("\r", "")
            handle.write(f"{key}={clean}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a US quote snapshot")
    parser.add_argument("--ticker", required=True)
    parser.add_argument(
        "--holders", action="store_true", help="Also print top institutional holders"
    )
    args = parser.parse_args()

    ticker = args.ticker.strip().upper()

    try:
        quote = fetch_quote(ticker)
    except Exception as exc:
        # Exit non-zero so the workflow marks this step failed and the report
        # visibly falls back to web_search rather than degrading in silence.
        print(f"::error::{exc}")
        return 1

    print(f"Quote for {quote['name']} ({quote['ticker']})")
    for key, value in quote.items():
        if value not in ("", None):
            print(f"  {key:24} {value}")

    if args.holders:
        holders = fetch_top_holders(ticker)
        if holders:
            print("\nTop institutional holders (13F, lags up to 45 days):")
            for row in holders:
                print(
                    f"  {row['holder'][:40]:42} {row['pct_out']:>6}%  "
                    f"as of {row['date_reported']}"
                )

    write_github_output(quote)
    return 0


if __name__ == "__main__":
    sys.exit(main())
