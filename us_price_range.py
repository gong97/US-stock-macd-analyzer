"""All-time high and low per ticker for the daily report's per-ticker rows (the user's request, 2026-10-18).

From Yahoo monthly bars over the whole history with auto_adjust, which scales past prices for splits and
dividends multiplicatively -- so the range is in today's price terms and can be read against today's close,
and is never negative. It is not the price that traded at the time (AAPL's adjusted 1985 low is $0.05).
The A-share report does the same (Macd-Qlib-Analyzer price_range.py), where the free data needed a
workaround that Yahoo does not.

A failed fetch returns None and the field is simply not shown.
"""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd

logger = logging.getLogger(__name__)

RANGE_NOTE = (
    "All-time = lowest low ~ highest high of monthly bars since listing (month in brackets), adjusted for "
    "splits and dividends into today's price terms, so it can be read against today's close; not the "
    "prices that traded at the time."
)


def _yf_monthly(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(ticker).history(period="max", interval="1mo", auto_adjust=True)


def all_time_range(ticker: str, history: Callable[[str], pd.DataFrame] = _yf_monthly) -> dict | None:
    """{"high", "high_month", "low", "low_month", "since"} or None."""
    try:
        h = history(ticker)
        if h is None or h.empty:
            return None
        h = h[(h["High"] > 0) & (h["Low"] > 0)]
        if h.empty:
            return None
        hi, lo = h["High"].idxmax(), h["Low"].idxmin()
        return {"high": float(h.loc[hi, "High"]), "high_month": hi.strftime("%Y-%m"),
                "low": float(h.loc[lo, "Low"]), "low_month": lo.strftime("%Y-%m"),
                "since": h.index[0].strftime("%Y-%m")}
    except Exception as exc:  # supplementary; the report goes out without it
        logger.warning("all-time range for %s failed: %s", ticker, exc)
        return None


def _price(v: float) -> str:
    return f"{v:,.2f}" if v >= 1 else f"{v:.4f}"


def format_range(r: dict | None) -> str:
    if not r:
        return ""
    return f"All-time {_price(r['low'])} ({r['low_month']}) ~ {_price(r['high'])} ({r['high_month']})"
