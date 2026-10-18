r"""Weekly ML ranking of US small and mid caps, published for the daily report.

What it is for
--------------
A weak reference, never scored (decided 2026-10-06, as in the A-share
report): the model's edge sits in the bottom tail of small and mid caps
(docs/ml-findings.md, "Where the edge sits"); the top of the ranking is no
better than the median, and S&P 500 names at the bottom of the market did
not lag at all. So the report lists the bottom: the 10 lowest-ranked small
and mid caps with a close of at least $10 (the user's choice, 2026-10-06;
measured 2025-01 ~ 2026-08 at -0.183 percentile over 10 days, t -9.3, 84% of
75 weeks below the median). Large caps get nothing.

Each run
--------
1. Train on broad_pit (the point-in-time universe, scripts/pit_universe.py)
   from 2016-01-01 to the last session with a complete 10-day label, at the
   production capacity (60 fixed trees). Retrained every week: about 15
   minutes, and no model file to keep or age.
2. Score the latest session for broad_pit's current members, drop today's
   S&P 500 (instruments/sp500.txt from the same store) and names whose last
   close is under $5 (MIN_LAST_CLOSE), rank 0 (weakest) to 1.
3. Pick the bottom list: the LIST_SIZE lowest-ranked names whose last close
   is at least LIST_MIN_CLOSE. Write it into us_ml_smallmid.meta.json and
   upload that to the release us-ml-latest; the daily report downloads it and
   adds live market data. The full ranking stays local (us_ml_smallmid.csv).
   Each listed name carries vol_thin: whether it sits in the day's top third
   by predicted volatility and below the median 20-day dollar volume, among
   every scored name with a real close >= $5 (S&P 500 included, as in the test).
   There the model ranks better than elsewhere (ml-vol-thin-better-us,
   confirmed on unused 2019-2021 predictions: IC +0.066 vs +0.029, t 3.50).
4. Append the whole ranking to ~/.qlib/forward_archive/ml_rank_log.csv (the
   peers the list is scored against) and the list to ml_bottom_log.csv, and
   every ranked symbol to ml_symbols.txt, which us_forward_archive.py adds to
   the names it archives. The forward review (ml-avoid-forward) is scored
   from these. Never deleted.

Refuses to publish when a feature column is entirely NaN (check_feature_coverage)
or fewer than MIN_NAMES names were scored.

Run weekly from scripts/rebuild_qlib_data.ps1, after the broad build
(--keep-all) and scripts/pit_universe.py:
    .\.venv\Scripts\python.exe us_ml_publish.py
    .\.venv\Scripts\python.exe us_ml_publish.py --no-upload     # local check
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
logger = logging.getLogger("us_ml_publish")

REPO = Path(__file__).resolve().parent
QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "us_data"
ARCHIVE_DIR = Path.home() / ".qlib" / "forward_archive"
OUT_DIR = Path.home() / ".qlib" / "us_ml"
GITHUB_REPO = "gong97/US-stock-macd-analyzer"
RELEASE = "us-ml-latest"
MARKET = "broad_pit"
TRAIN_START = "2016-01-01"
AVOID_SHARE = 0.10
MIN_NAMES = 1500
# Current price floor for the published ranking. broad_pit's $5 rule reads
# adjusted history, which a later reverse split scales up: FFAI showed a
# 250-day median of $55.50 at a last close of $1.23 (2026-10-02). The last
# close is the real one, so it is checked here; names below it are not ranked.
MIN_LAST_CLOSE = 5.0
# The list the report shows (the user's spec, 2026-10-06).
LIST_SIZE = 10
LIST_MIN_CLOSE = 10.0
# The subset where the model ranks better (scripts/ml_vol_illiquid_us.py): predicted volatility (mean of the
# 5/20/60-session annualised std) in the top third, 20-session mean dollar volume below the median.
VOL_THIN_VOL_RANK = 2 / 3
VOL_THIN_LIQ_RANK = 0.5
VOL_WINDOWS = (5, 20, 60)
LIQ_WINDOW = 20
CSV_NAME = "us_ml_smallmid.csv"
META_NAME = "us_ml_smallmid.meta.json"
EVIDENCE = (
    "Weak reference, never scored. Measured 2025-01 ~ 2026-08 (75 weekly lists, a period "
    "that overlaps the model's own validation, so a description, not a test): the 10 "
    "lowest-ranked small/mid caps over $10 returned about 9 points less than the median "
    "over the next 10 days (percentile -0.18, t -9.3, below the median in 84% of weeks). "
    "Not measured: borrow cost or availability, squeezes, slippage. The model's top names "
    "were no better than the median and large caps at the bottom did not lag. Forward "
    "review registered (ml-avoid-forward, first look 2027-01). Names tagged high volatility / "
    "thin trading sit where the model ranks better (confirmed on unused 2019-2021 data: IC 0.066 "
    "vs 0.029 elsewhere, t 3.50; forward review ml-vol-thin-forward, 2027-04)."
)


def members_on(instruments: Path, day: pd.Timestamp) -> set[str]:
    """Symbols whose membership span in an instruments file covers *day*."""
    out = set()
    for line in instruments.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and pd.Timestamp(parts[1]) <= day <= pd.Timestamp(parts[2]):
            out.add(parts[0])
    return out


def rank_smallmid(
    scores: pd.Series,
    exclude: set[str],
    avoid_share: float = AVOID_SHARE,
    last_close: pd.Series | None = None,
    min_last_close: float = MIN_LAST_CLOSE,
) -> pd.DataFrame:
    """Percentile ranks among the names not excluded; the bottom share flagged.

    With *last_close*, names under *min_last_close* (or with no price) are
    left out before ranking.
    """
    s = scores.drop(labels=[x for x in scores.index if x in exclude]).dropna()
    if last_close is not None:
        s = s[last_close.reindex(s.index).fillna(0) >= min_last_close]
    rank = s.rank(pct=True, method="average")
    out = pd.DataFrame({"symbol": rank.index, "score": s[rank.index].round(5).values,
                        "rank_pct": rank.round(4).values})
    out["avoid"] = out["rank_pct"] <= avoid_share
    return out.sort_values("rank_pct").reset_index(drop=True)


def vol_thin_ranks(close: pd.DataFrame, volume: pd.DataFrame, eligible: list[str]) -> pd.DataFrame:
    """Last row's predicted-volatility and dollar-volume percentile ranks among *eligible*, plus the flag.

    close / volume: [datetime x symbol], at least 61 sessions. Same definitions as scripts/ml_vol_illiquid_us.py.
    """
    import math

    ret = close / close.shift(1) - 1
    pred_vol = sum(ret.rolling(w, min_periods=max(3, int(w * 0.8))).std() for w in VOL_WINDOWS) / len(VOL_WINDOWS)
    pred_vol = pred_vol * math.sqrt(252)
    liq = (close * volume).rolling(LIQ_WINDOW, min_periods=15).mean()
    last = pd.DataFrame({"pred_vol": pred_vol.iloc[-1], "dollar_volume": liq.iloc[-1]})
    last = last.reindex([s for s in eligible if s in last.index]).dropna()
    last["vol_rank"] = last["pred_vol"].rank(pct=True)
    last["liq_rank"] = last["dollar_volume"].rank(pct=True)
    last["vol_thin"] = (last["vol_rank"] > VOL_THIN_VOL_RANK) & (last["liq_rank"] < VOL_THIN_LIQ_RANK)
    return last


def train_and_score(qlib_dir: Path) -> tuple[pd.Series, pd.Series, pd.Timestamp, str]:
    import qlib
    from qlib.constant import REG_US
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data import D
    from qlib.data.dataset import DatasetH

    from us_qlib_handler import MAX_ABS_LABEL, Alpha158US
    from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity
    from us_train_qlib_model import LABEL_HORIZON, check_feature_coverage, set_seeds

    qlib.init(provider_uri=str(qlib_dir), region=REG_US)
    set_seeds()
    calendar = D.calendar(start_time=TRAIN_START)
    latest = pd.Timestamp(calendar[-1])
    # The label runs open[t+1] -> close[t+H], so the last complete one is H+1 back.
    train_end = pd.Timestamp(calendar[-(LABEL_HORIZON + 2)])
    pred_start = pd.Timestamp(calendar[-5])
    logger.info("train %s .. %s, score %s", TRAIN_START, train_end.date(), latest.date())

    handler = Alpha158US(
        start_time=TRAIN_START, end_time=str(latest.date()),
        fit_start_time=TRAIN_START, fit_end_time=str(train_end.date()),
        instruments=MARKET, label_horizon=LABEL_HORIZON, label_mode="return",
        learn_processors=[
            {"class": "MaskExtremeLabel", "module_path": "us_qlib_handler", "kwargs": {"max_abs": MAX_ABS_LABEL}},
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
    )
    dataset = DatasetH(handler=handler, segments={
        "train": (TRAIN_START, str(train_end.date())),
        "test": (str(pred_start.date()), str(latest.date())),
    })
    if not check_feature_coverage(dataset, "test"):
        raise RuntimeError("a feature column is entirely NaN on the scoring days; not publishing")
    model = LGBModel(**LGB_PARAMS)
    fit_fixed_capacity(model, dataset, DEFAULT_FIXED_TREES)
    pred = model.predict(dataset, segment="test")
    day_scores = pred.xs(latest, level="datetime")
    closes = D.features(list(day_scores.index), ["$close"], start_time=latest, end_time=latest)
    last_close = closes["$close"].droplevel("datetime")
    return day_scores, last_close, latest, str(train_end.date())


def load_vol_thin(qlib_dir: Path, symbols: list[str], last_close: pd.Series, latest: pd.Timestamp) -> pd.DataFrame:
    """vol_thin_ranks over every scored name with a real close >= MIN_LAST_CLOSE (qlib already initialised)."""
    from qlib.data import D

    start = D.calendar(end_time=str(latest.date()))[-(max(VOL_WINDOWS) + 5)]
    f = D.features(symbols, ["$close", "$volume"], start_time=start, end_time=latest)
    close = f["$close"].unstack(level="instrument").sort_index()
    volume = f["$volume"].unstack(level="instrument").sort_index()
    eligible = [s for s in symbols if last_close.get(s, 0) >= MIN_LAST_CLOSE]
    return vol_thin_ranks(close, volume, eligible)


def log_ranking(table: pd.DataFrame, as_of: str, archive_dir: Path = ARCHIVE_DIR) -> None:
    """Record the published ranking for the forward review; one copy per as_of date."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    log = archive_dir / "ml_rank_log.csv"
    if log.exists() and as_of in set(pd.read_csv(log, usecols=["as_of"])["as_of"].astype(str)):
        logger.info("ranking for %s already logged", as_of)
    else:
        table.assign(as_of=as_of)[["as_of", "symbol", "rank_pct"]].to_csv(
            log, mode="a", header=not log.exists(), index=False)

    # Names that left the frozen lists, or joined after them, still need prices.
    names = archive_dir / "ml_symbols.txt"
    known = set(names.read_text(encoding="utf-8").split()) if names.exists() else set()
    known |= set(table["symbol"])
    names.write_text("\n".join(sorted(known)) + "\n", encoding="utf-8")


def bottom_list(
    table: pd.DataFrame,
    last_close: pd.Series,
    size: int = LIST_SIZE,
    min_close: float = LIST_MIN_CLOSE,
    vol_thin: pd.DataFrame | None = None,
) -> list[dict]:
    """Price filter first, then the *size* lowest-ranked of what is left.

    ``position`` counts from the bottom among the names over *min_close*
    (1 = lowest), out of ``eligible``; ``rank_pct`` stays the rank among
    all names ranked that week.
    """
    close = last_close.reindex(table["symbol"]).values
    eligible = table.assign(close=close)
    eligible = eligible[eligible["close"] >= min_close].sort_values("score")
    picked = eligible.head(size)
    out = [
        {"symbol": r.symbol, "score": float(r.score), "rank_pct": float(r.rank_pct),
         "close": round(float(r.close), 2), "position": i + 1, "eligible": int(len(eligible))}
        for i, r in enumerate(picked.itertuples())
    ]
    if vol_thin is not None:
        for row in out:
            if row["symbol"] in vol_thin.index:
                v = vol_thin.loc[row["symbol"]]
                row.update(vol_thin=bool(v["vol_thin"]), vol_rank=round(float(v["vol_rank"]), 3),
                           liq_rank=round(float(v["liq_rank"]), 3))
    return out


def log_vol_thin(table: pd.DataFrame, vol_thin: pd.DataFrame, as_of: str, archive_dir: Path = ARCHIVE_DIR) -> None:
    """The subset flag for every ranked name, one copy per as_of date: what ml-vol-thin-forward scores."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    log = archive_dir / "ml_vol_thin_log.csv"
    if log.exists() and as_of in set(pd.read_csv(log, usecols=["as_of"])["as_of"].astype(str)):
        return
    rows = vol_thin.reindex(table["symbol"]).dropna(subset=["vol_rank"])
    rows = rows.assign(as_of=as_of, symbol=rows.index)
    rows[["as_of", "symbol", "vol_rank", "liq_rank", "vol_thin"]].to_csv(
        log, mode="a", header=not log.exists(), index=False)


def log_bottom(bottom: list[dict], as_of: str, archive_dir: Path = ARCHIVE_DIR) -> None:
    """The list as shown, one copy per as_of date: what ml-avoid-forward scores."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    log = archive_dir / "ml_bottom_log.csv"
    if log.exists() and as_of in set(pd.read_csv(log, usecols=["as_of"])["as_of"].astype(str)):
        return
    pd.DataFrame(bottom).assign(as_of=as_of)[["as_of", "position", "symbol", "score", "rank_pct", "close"]].to_csv(
        log, mode="a", header=not log.exists(), index=False)


def upload(paths: list[Path]) -> None:
    def gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["gh", *args, "--repo", GITHUB_REPO], capture_output=True, text=True, check=check)

    if gh("release", "view", RELEASE, check=False).returncode != 0:
        gh("release", "create", RELEASE, "--title", "US ML small/mid-cap ranking (latest)",
           "--notes", "Weekly, written by us_ml_publish.py on the local machine. " + EVIDENCE)
    gh("release", "upload", RELEASE, *map(str, paths), "--clobber")
    logger.info("uploaded %s to %s", ", ".join(p.name for p in paths), RELEASE)


def run(qlib_dir: Path = QLIB_DIR, out_dir: Path = OUT_DIR, do_upload: bool = True) -> int:
    scores, last_close, latest, train_end = train_and_score(qlib_dir)
    inst = qlib_dir / "instruments"
    current = members_on(inst / f"{MARKET}.txt", latest)
    # sp500.txt lists today's constituents (its dates are data ranges, not membership).
    sp500 = {l.split("\t")[0] for l in (inst / "sp500.txt").read_text(encoding="utf-8").splitlines() if l}
    scores = scores[[s for s in scores.index if s in current]]
    table = rank_smallmid(scores, exclude=sp500, last_close=last_close)
    if len(table) < MIN_NAMES:
        logger.error("only %d small/mid caps scored (< %d); not publishing", len(table), MIN_NAMES)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = out_dir / CSV_NAME, out_dir / META_NAME
    table.to_csv(csv_path, index=False)
    vol_thin = load_vol_thin(qlib_dir, list(scores.index), last_close, latest)
    bottom = bottom_list(table, last_close, vol_thin=vol_thin)
    meta = {
        "as_of": str(latest.date()),
        "generated": datetime.now().isoformat(timespec="seconds"),
        "trained_through": train_end,
        "universe": f"{MARKET} members on {latest.date()} outside the S&P 500, last close >= ${MIN_LAST_CLOSE:.0f}",
        "names": int(len(table)),
        "list_size": LIST_SIZE,
        "list_min_close": LIST_MIN_CLOSE,
        "bottom": bottom,
        "evidence": EVIDENCE,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    log_ranking(table, str(latest.date()))
    log_bottom(bottom, str(latest.date()))
    log_vol_thin(table, vol_thin, str(latest.date()))

    logger.info("%d small/mid caps ranked as of %s; bottom list: %s",
                meta["names"], meta["as_of"], ", ".join(b["symbol"] for b in bottom))
    if do_upload:
        # The full ranking stays local; the report shows only the list.
        upload([meta_path])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--qlib-dir", default=str(QLIB_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(Path(args.qlib_dir), Path(args.out_dir), not args.no_upload)


if __name__ == "__main__":
    sys.exit(main())
