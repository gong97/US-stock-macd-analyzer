"""GICS sector lookup for the S&P 500, with a cached local copy.

Sector membership is needed for industry-relative features: a stock up 18%
while its sector is up 15% has done far less than the raw number suggests, and
a stock down 1% in a sector down 5% has done considerably more.

The mapping comes from the same constituents CSV `us_qlib_data.py` already
downloads, so no new data source is introduced. It is cached to disk because
the feature processor runs inside training loops where a network call per
invocation would be both slow and a failure point.

Coverage is S&P 500 only. Names outside it resolve to None and are left
unadjusted rather than being lumped into a synthetic "other" bucket -- a
bucket of unrelated companies has no meaningful mean to subtract.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from us_env import env_int

logger = logging.getLogger(__name__)

CACHE_PATH = Path(
    os.environ.get("US_SECTOR_CACHE", Path(__file__).parent / "cache" / "sectors.json")
)

# Refresh interval. Index membership and sector reclassifications move slowly;
# a month-old map is not a source of error worth a network call per run.
CACHE_MAX_AGE_DAYS = env_int("US_SECTOR_CACHE_DAYS", 30)

CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies"
    "/main/data/constituents.csv"
)

_MEMO: dict[str, str] | None = None


def _load_cache() -> dict[str, str] | None:
    if not CACHE_PATH.is_file():
        return None

    age = datetime.now() - datetime.fromtimestamp(CACHE_PATH.stat().st_mtime)
    if age > timedelta(days=CACHE_MAX_AGE_DAYS):
        logger.info("sector cache is %d days old; refreshing", age.days)
        return None

    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("could not read the sector cache: %s", exc)
        return None


def _fetch() -> dict[str, str]:
    import pandas as pd

    frame = pd.read_csv(CONSTITUENTS_URL)
    # Indices publish BRK.B where yfinance and this dataset use BRK-B.
    return {
        str(row["Symbol"]).strip().replace(".", "-"): str(row["GICS Sector"]).strip()
        for _, row in frame.iterrows()
        if str(row.get("Symbol", "")).strip() and str(row.get("GICS Sector", "")).strip()
    }


def get_sector_map(refresh: bool = False) -> dict[str, str]:
    """Return {ticker: GICS sector}, cached in memory and on disk.

    Returns whatever is available on failure -- an empty map, or a stale cache.
    Industry-relative features degrade to no adjustment, which is the same
    behaviour as before they existed.
    """
    global _MEMO

    if _MEMO is not None and not refresh:
        return _MEMO

    if not refresh:
        cached = _load_cache()
        if cached:
            _MEMO = cached
            return _MEMO

    try:
        mapping = _fetch()
    except Exception as exc:
        logger.warning("could not fetch sectors: %s", exc)
        # A stale cache beats no sectors: memberships change slowly.
        stale = None
        if CACHE_PATH.is_file():
            try:
                stale = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                stale = None
        _MEMO = stale or {}
        return _MEMO

    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("could not write the sector cache: %s", exc)

    logger.info("sector map: %d tickers across %d sectors",
                len(mapping), len(set(mapping.values())))
    _MEMO = mapping
    return _MEMO
