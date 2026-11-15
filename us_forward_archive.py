r"""Forward price archive for the forward reviews in the research ledger.

Why this exists
---------------
insider-buying-us-forward, pead-us-forward and skill4-forward score events
that happen after 2026-10-05 against frozen lists of names
(docs/forward_universe_*_20261005.txt). The qlib store cannot serve them:
the weekly rebuild re-resolves its universe, so a name that delists or drops
out of the top 3000 vanishes from instruments/*.txt and its bins stop being
updated, and broad is re-ranked on liquidity from inside the period being
tested. Scored from that store, a forward sample quietly turns back into
survivors chosen with in-period data (docs/research-workflow.md 4.11).

What it keeps
-------------
One table, ~/.qlib/forward_archive/prices.parquet: symbol, date, OHLCV for
every name on the frozen lists and every name the weekly ML ranking has
published (ml_symbols.txt), from the first run on. Each run downloads the
last ~90 sessions by name and merges:

  * dates the new download covers are replaced by it;
  * dates it no longer covers stay as they were -- this is what keeps a
    delisted name's history after Yahoo has dropped it;
  * yfinance re-adjusts the whole history after every split and dividend,
    so older rows are rescaled onto the new basis by the median price ratio
    over the overlapping dates (volume by its own ratio, since a dividend
    moves prices but not volume). A window's return then never mixes bases.

No dated copies accumulate: the table grows by one row per name per session
(about 0.8M rows a year). snapshots.jsonl logs each run.

A name with no overlap (the task missed ~3 months) cannot be rescaled; it is
logged as a basis break and a return spanning that gap must not be used.

Run weekly from scripts/rebuild_qlib_data.ps1:
    .\.venv\Scripts\python.exe us_forward_archive.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent
LISTS = (
    REPO / "docs" / "forward_universe_broad_20261005.txt",
    REPO / "docs" / "forward_universe_sp500_20261005.txt",
)
ARCHIVE_DIR = Path.home() / ".qlib" / "forward_archive"
COLUMNS = ["open", "high", "low", "close", "volume"]
# Calendar days, about 90 sessions: enough overlap to rescale across a few
# missed weekly runs, short enough to keep the download quick.
LOOKBACK_DAYS = 130
# Below this share of names returned, the download is throttled rather than
# a wave of delistings; writing it would record nothing wrong, but logging
# it as a normal run would hide that nothing new arrived.
MIN_COVERAGE = 0.5
# Price ratios this close to 1 are the same basis (float noise in Yahoo data).
SAME_BASIS = 1e-6
# A median price ratio outside this band is more likely a bad download than a
# corporate action (a 1:50 reverse split is about the largest seen). The rows
# are still rescaled, so a window's return stays on one basis, but the name
# is logged under "suspect" so the run can be checked against the previous
# table (prices.prev.parquet, kept by write_archive) before it is overwritten.
SUSPECT_RATIO = (0.02, 50.0)


def load_symbols(lists: tuple[Path, ...] = LISTS) -> list[str]:
    symbols: set[str] = set()
    for path in lists:
        symbols.update(s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip())
    return sorted(symbols)


def to_long(frames: dict) -> pd.DataFrame:
    """{symbol: yfinance frame} -> one long table with lowercase columns."""
    parts = []
    for symbol, frame in frames.items():
        f = frame.rename(columns=str.lower)
        missing = [c for c in COLUMNS if c not in f.columns]
        if missing:
            logger.warning("%s: no %s column(s), skipped", symbol, ", ".join(missing))
            continue
        f = f[COLUMNS].dropna(subset=["close"])
        if f.empty:
            continue
        f = f.reset_index().rename(columns={f.index.name or "index": "date"})
        f["date"] = pd.to_datetime(f["date"]).dt.tz_localize(None).dt.normalize()
        f.insert(0, "symbol", symbol)
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["symbol", "date", *COLUMNS])
    return pd.concat(parts, ignore_index=True)


def merge(archive: pd.DataFrame, fresh: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fold *fresh* into *archive*, rescaling older rows onto fresh's basis."""
    stats = {"new_symbols": 0, "rescaled": [], "basis_breaks": [], "suspect": []}
    if archive.empty:
        stats["new_symbols"] = fresh["symbol"].nunique()
        return fresh.sort_values(["symbol", "date"]).reset_index(drop=True), stats

    old_by = dict(tuple(archive.groupby("symbol", sort=False)))
    out = [g for s, g in old_by.items() if s not in set(fresh["symbol"])]

    for symbol, new in fresh.groupby("symbol", sort=False):
        old = old_by.get(symbol)
        if old is None:
            stats["new_symbols"] += 1
            out.append(new)
            continue

        both = old.merge(new, on="date", suffixes=("_old", "_new"))
        both = both[(both["close_old"] > 0) & (both["close_new"] > 0)]
        keep = old[~old["date"].isin(new["date"])].copy()

        if both.empty:
            if not keep.empty:
                stats["basis_breaks"].append(symbol)
        else:
            price_ratio = float((both["close_new"] / both["close_old"]).median())
            if not SUSPECT_RATIO[0] <= price_ratio <= SUSPECT_RATIO[1]:
                stats["suspect"].append(symbol)
            if abs(price_ratio - 1.0) > SAME_BASIS:
                keep[["open", "high", "low", "close"]] *= price_ratio
                stats["rescaled"].append(symbol)
            vol = both[(both["volume_old"] > 0) & (both["volume_new"] > 0)]
            if not vol.empty:
                volume_ratio = float((vol["volume_new"] / vol["volume_old"]).median())
                if abs(volume_ratio - 1.0) > SAME_BASIS:
                    keep["volume"] *= volume_ratio

        out.append(pd.concat([keep, new], ignore_index=True))

    merged = pd.concat(out, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    return merged, stats


def write_archive(merged: pd.DataFrame, path: Path) -> None:
    """Replace *path* atomically, keeping the table it replaces as ``<stem>.prev.parquet``.

    The archive holds history Yahoo no longer serves, and every run rescales
    the old rows by what it just downloaded, so one bad response would
    rewrite a name's past for good. The previous table is the only undo.
    """
    tmp = path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    if path.exists():
        shutil.copy2(path, path.with_suffix(".prev.parquet"))
    os.replace(tmp, path)


def run(archive_dir: Path = ARCHIVE_DIR, lookback_days: int = LOOKBACK_DAYS, pause: float = 2.0) -> int:
    from us_qlib_data import fetch_prices

    # Plus every name the weekly ML ranking has published (us_ml_publish.py),
    # which the ml-avoid-forward review scores and which can fall outside the
    # frozen lists.
    extra = archive_dir / "ml_symbols.txt"
    symbols = load_symbols(LISTS + ((extra,) if extra.exists() else ()))
    start = (date.today() - timedelta(days=lookback_days)).isoformat()
    frames = fetch_prices(symbols, start=start, pause_seconds=pause)
    fresh = to_long(frames)
    fetched = fresh["symbol"].nunique() if not fresh.empty else 0

    if fetched < MIN_COVERAGE * len(symbols):
        logger.error("only %d of %d names returned; throttled, archive not updated", fetched, len(symbols))
        return 1

    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / "prices.parquet"
    archive = pd.read_parquet(path) if path.exists() else fresh.iloc[0:0]
    merged, stats = merge(archive, fresh)
    write_archive(merged, path)

    missing = sorted(set(symbols) - set(fresh["symbol"]))
    record = {
        "run": date.today().isoformat(),
        "requested": len(symbols),
        "fetched": fetched,
        "missing": len(missing),
        "missing_examples": missing[:20],
        "new_symbols": stats["new_symbols"],
        "rescaled": len(stats["rescaled"]),
        "basis_breaks": stats["basis_breaks"],
        "suspect": stats["suspect"],
        "rows": len(merged),
        "last_date": str(merged["date"].max().date()),
    }
    with open(archive_dir / "snapshots.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    logger.info("archive: %s", record)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive-dir", default=str(ARCHIVE_DIR))
    ap.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    ap.add_argument("--pause", type=float, default=2.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(Path(args.archive_dir), args.lookback_days, args.pause)


if __name__ == "__main__":
    raise SystemExit(main())
