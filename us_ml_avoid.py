"""The ML bottom-10 small/mid-cap list for the daily report, with market data for a short decision.

us_ml_publish.py runs on the local machine every week: it ranks small and mid
caps outside the S&P 500 and uploads us_ml_smallmid.meta.json to the release
us-ml-latest, holding the 10 lowest-ranked names with a close of at least $10.
The daily-report workflow downloads it and points US_ML_AVOID_PATH at it. Here
each name gets live data at report time: price and recent moves, size and
liquidity, short interest, earnings date, ownership. A weak reference, never
scored; the report's own tickers (all S&P 500) are not on it.

Not available from free sources and said so in the section: borrow cost and
whether shares can be borrowed at all. Check those at the broker.

Off unless US_ML_AVOID_PATH is set, like the ML rank before it: a file that
happens to be lying around must not switch a section on. When it is set but
the file is missing or older than MAX_AGE_DAYS, the section says so instead
of disappearing.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from us_env import env_int

logger = logging.getLogger(__name__)

# Published weekly; a little over a week of slack for a missed Saturday run.
MAX_AGE_DAYS = env_int("US_ML_AVOID_MAX_AGE_DAYS", 10)
# Training freshness, checked separately: a fresh ranking can come from a model
# that stopped learning long ago (us_train_qlib_model.py's defaults train to
# about 330 days back). us_ml_publish.py retrains every run to 12 sessions
# before the ranking date, so a wider gap means that has changed.
MAX_TRAINING_LAG_DAYS = 30
# Flags. Short interest this high, or this many days to cover, is where squeezes
# start; a holding period of 10 sessions spans about 14 calendar days; below
# this average daily dollar volume a position is hard to get out of.
SQUEEZE_SHORT_FLOAT = 0.20
# 5 days, not 7: the user's choice (2026-10-18). Rules of thumb, untested.
SQUEEZE_DAYS_TO_COVER = 5.0
EARNINGS_WINDOW_DAYS = 14
THIN_DOLLAR_VOLUME = 2e6

INFO_FIELDS = (
    "shortName", "sector", "industry", "marketCap", "floatShares", "sharesShort",
    "sharesShortPriorMonth", "shortPercentOfFloat", "shortRatio", "dateShortInterest",
    "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "heldPercentInsiders",
    "heldPercentInstitutions", "earningsTimestampStart", "earningsTimestamp",
)


def load_avoid(path: str | None = None, today: date | None = None) -> dict | None:
    """None when switched off; otherwise a status dict carrying the list."""
    path = (path if path is not None else os.environ.get("US_ML_AVOID_PATH", "")).strip()
    if not path:
        return None
    meta_path = Path(path)
    if not meta_path.is_file():
        return {"status": "missing", "detail": "nothing was downloaded from us-ml-latest"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        as_of = date.fromisoformat(meta["as_of"])
        bottom = list(meta["bottom"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return {"status": "missing", "detail": f"unreadable file ({exc})"}

    age = ((today or date.today()) - as_of).days
    try:
        lag = (as_of - date.fromisoformat(meta["trained_through"])).days
    except (KeyError, TypeError, ValueError):
        lag = None                       # unknown counts as too old
    if age > MAX_AGE_DAYS:
        status, reason = "stale", "ranking"
    elif lag is None or lag > MAX_TRAINING_LAG_DAYS:
        status, reason = "stale", "model"
    else:
        status, reason = "ok", None
    return {
        "status": status,
        "stale_reason": reason,
        "trained_through": meta.get("trained_through"),
        "training_lag_days": lag,
        "as_of": meta["as_of"],
        "age_days": age,
        "names": meta.get("names"),
        "list_min_close": meta.get("list_min_close", 10.0),
        "bottom": bottom,
        "evidence": meta.get("evidence", ""),
    }


def _yf_history(symbols: list[str]) -> dict:
    import yfinance as yf

    raw = yf.download(symbols, period="3mo", interval="1d", auto_adjust=True,
                      progress=False, threads=True, group_by="ticker")
    out = {}
    for s in symbols:
        try:
            f = raw[s] if len(symbols) > 1 else raw
            f = f.dropna(how="all")
            if not f.empty:
                out[s] = f
        except KeyError:
            continue
    return out


def _yf_info(symbol: str) -> dict:
    import yfinance as yf

    info = yf.Ticker(symbol).info or {}
    return {k: info.get(k) for k in INFO_FIELDS}


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def market_data(
    symbols: list[str],
    history: Callable[[list[str]], dict] = _yf_history,
    info: Callable[[str], dict] = _yf_info,
    today: date | None = None,
) -> dict[str, dict]:
    """Per symbol: price, moves, liquidity, short interest, earnings, ownership, flags.

    Never raises: a name whose data cannot be fetched gets what could be, and
    the rest shows as n/a.
    """
    today = today or date.today()
    try:
        hist = history(symbols)
    except Exception as exc:
        logger.warning("ML list: price history failed: %s", exc)
        hist = {}

    out = {}
    for s in symbols:
        row: dict = {}
        f = hist.get(s)
        if f is not None and len(f) >= 2:
            cols = {str(c).lower(): c for c in f.columns}
            close, high, low, vol = (f[cols[k]] for k in ("close", "high", "low", "volume"))
            row["price"] = float(close.iloc[-1])
            row["chg_1d"] = float(close.iloc[-1] / close.iloc[-2] - 1)
            if len(close) > 20:
                row["chg_20d"] = float(close.iloc[-1] / close.iloc[-21] - 1)
            row["dollar_volume_20d"] = float((close * vol).tail(20).mean())
            row["range_pct_14d"] = float(((high - low) / close).tail(14).mean())
            row["price_date"] = str(f.index[-1].date())
        try:
            row.update({k: v for k, v in info(s).items() if v is not None})
        except Exception as exc:
            logger.warning("ML list: info for %s failed: %s", s, exc)

        flags = []
        spf, dtc = _num(row.get("shortPercentOfFloat")), _num(row.get("shortRatio"))
        if (spf is not None and spf >= SQUEEZE_SHORT_FLOAT) or (dtc is not None and dtc >= SQUEEZE_DAYS_TO_COVER):
            flags.append("squeeze risk")
        earn = None
        for key in ("earningsTimestampStart", "earningsTimestamp"):
            ts = _num(row.get(key))
            if ts:
                d = datetime.fromtimestamp(ts, tz=timezone.utc).date()
                if d >= today and (earn is None or d < earn):
                    earn = d
        if earn:
            row["next_earnings"] = str(earn)
            if (earn - today).days <= EARNINGS_WINDOW_DAYS:
                flags.append("earnings inside a 10-day hold")
        dv = _num(row.get("dollar_volume_20d"))
        if dv is not None and dv < THIN_DOLLAR_VOLUME:
            flags.append("thin trading")
        row["flags"] = flags
        out[s] = row
    return out


def _money(v) -> str:
    v = _num(v)
    if v is None:
        return "n/a"
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= size:
            return f"${v / size:.1f}{unit}"
    return f"${v:.0f}"


def _pct(v, signed: bool = False) -> str:
    v = _num(v)
    if v is None:
        return "n/a"
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def _plain(v, spec: str = ".2f") -> str:
    """A number as text, "n/a" only when it is missing (0 is a value)."""
    v = _num(v)
    return "n/a" if v is None else format(v, spec)


def _shares(v) -> str:
    v = _num(v)
    if v is None:
        return "n/a"
    return f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}K"


def describe_rows(info: dict, market: dict[str, dict]) -> list[dict]:
    """Each listed name as three text lines plus its flags, shared by HTML and plain text."""
    rows = []
    for b in info["bottom"]:
        s = b["symbol"]
        m = market.get(s, {})
        price = _num(m.get("price"))
        head = (f"{s} {m.get('shortName', '')}".strip()
                + f" | ${price:.2f} ({_pct(m.get('chg_1d'), True)})" if price is not None
                else f"{s} {m.get('shortName', '')}".strip() + f" | ${b['close']:.2f} at ranking")
        head += f" | ML score {b['score']:+.4f}, #{b.get('position', '?')} lowest of {b.get('eligible', '?')} over ${info['list_min_close']:.0f}"
        # Where the model ranks better (ml-vol-thin-better-us): top third by predicted volatility, below median $ volume
        if b.get("vol_thin"):
            head += " | high vol, thin trading: ML more reliable"

        hi, lo = _num(m.get("fiftyTwoWeekHigh")), _num(m.get("fiftyTwoWeekLow"))
        off_high = f"{price / hi - 1:+.0%} from high" if price and hi else ""
        shorts = _num(m.get("sharesShort"))
        prior = _num(m.get("sharesShortPriorMonth"))
        short_chg = f", {shorts / prior - 1:+.0%} vs prior month" if shorts and prior else ""
        si_date = ""
        if _num(m.get("dateShortInterest")):
            si_date = f" (as of {datetime.fromtimestamp(m['dateShortInterest'], tz=timezone.utc).date()})"

        size = (f"Mkt cap {_money(m.get('marketCap'))} | avg $vol 20d {_money(m.get('dollar_volume_20d'))}"
                f" | float {_shares(m.get('floatShares'))}"
                f" | short {_pct(m.get('shortPercentOfFloat'))} of float, {_plain(m.get('shortRatio'), '.1f')} days to cover"
                f"{short_chg}{si_date}")
        range_52w = f"52w ${lo:.2f}-${hi:.2f} {off_high}".rstrip() if lo and hi else "52w n/a"
        context = (f"20d {_pct(m.get('chg_20d'), True)} | {range_52w}"
                   + f" | beta {_plain(m.get('beta'))} | daily range {_pct(m.get('range_pct_14d'))}"
                   f" | insiders {_pct(m.get('heldPercentInsiders'))}, institutions {_pct(m.get('heldPercentInstitutions'))}"
                   f" | next earnings {m.get('next_earnings', 'n/a')}"
                   f" | {m.get('sector', 'n/a')} / {m.get('industry', 'n/a')}")
        rows.append({"symbol": s, "head": head, "size": size, "context": context, "flags": m.get("flags", [])})
    return rows


def flag_note() -> str:
    """How the red flags are computed, shown under the list (text and HTML share it)."""
    return (
        f"Flags: squeeze risk = short interest >= {SQUEEZE_SHORT_FLOAT:.0%} of float, or >= "
        f"{SQUEEZE_DAYS_TO_COVER:g} days to cover (shares short / average daily volume); Yahoo data, "
        "reported by the exchanges twice a month, so about two weeks old (date shown); rules of thumb, "
        f"not tested. Earnings inside a 10-day hold = next earnings within {EARNINGS_WINDOW_DAYS} calendar "
        f"days. Thin trading = 20-day average dollar volume under {_money(THIN_DOLLAR_VOLUME)}."
    )


def describe_avoid(info: dict) -> str:
    """The section's lead sentence, shared by the HTML and plain-text versions."""
    if info["status"] == "missing":
        return f"Unavailable today ({info['detail']})."
    if info["status"] == "stale" and info.get("stale_reason") == "model":
        return (f"Not shown: the ranking of {info['as_of']} came from a model trained only through "
                f"{info.get('trained_through') or 'an unknown date'}; us_ml_publish.py should retrain "
                "every week, so check the local task.")
    if info["status"] == "stale":
        return (f"Not shown: the ranking is from {info['as_of']}, {info['age_days']} days old "
                "(refreshed weekly by the local task, which may have missed a run).")
    return (f"Ranking as of {info['as_of']} ({info['names']} small and mid caps outside the S&P 500): "
            f"the 10 lowest-ranked with a close of at least ${info['list_min_close']:.0f}. Market data "
            "at report time. Borrow cost and availability are not available here: check them at the "
            "broker before shorting.")


def attach_market_data(info: dict | None, fetch: Callable[[list[str]], dict] | None = None) -> dict | None:
    """Add the per-name rows (live market data) to a fresh list; in place, returns *info*."""
    if not info or info.get("status") != "ok":
        return info
    symbols = [b["symbol"] for b in info["bottom"]]
    market = (fetch or market_data)(symbols)
    info["rows"] = describe_rows(info, market)
    return info


def format_avoid_lines(info: dict | None) -> list[str]:
    """Plain-text version of the section."""
    if not info:
        return []
    lines = ["=== Small/Mid-Cap ML Bottom 10 (weak reference) ===", f"  {describe_avoid(info)}"]
    for r in info.get("rows") or []:
        lines.append(f"  {r['head']}")
        lines.append(f"      {r['size']}")
        lines.append(f"      {r['context']}")
        if r["flags"]:
            lines.append(f"      ! {', '.join(r['flags'])}")
    if info.get("rows"):
        lines.append(f"  {flag_note()}")
    if info.get("evidence"):
        lines.append(f"  {info['evidence']}")
    lines.append("")
    return lines
