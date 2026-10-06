r"""Design measurements for a mid/small-cap ML pick list: refresh cadence and what a top-N list did.

Why
---
pit-universe-retest (2026-10-05) found the broad ML signal holds on a
point-in-time universe (Rank IC +0.0589, t 5.80) and is zero on the S&P 500.
The user asked for a mid/small-cap pick list built on it, keeping the ML
score for the report's own tickers. Two things decide how to build it, and
neither is a verdict on the signal:

  1. Cadence. Predictions computed daily need a daily download of ~3000
     names; weekly ones ride on the Saturday task but are acted on up to a
     week late. How fast does the ranking lose its edge with delay?
  2. Expectations. Rank IC is about the whole ordering; a list is the top of
     it. What did the top 20 / 50 non-S&P names do, and how much does a weekly
     list turn over?

Already seen before writing this: all walk-forward numbers in
docs/walkforward_pit_broad_vs_sp500.json, including windows 7-9 (2025-01 ~
2026-06: +0.0421 / +0.0071 / +0.0264), which overlap the period used here.
This is therefore descriptive, not a test: it sets the cadence and the
caveats shown with the list. Whether the list works is a forward question
(to be registered when it ships).

Definitions
-----------
    Model     Alpha158US, label close[t+10]/open[t+1]-1, CSRankNorm, 60 fixed trees
              (production capacity), trained on broad_pit 2016-01-01 ~ 2024-12-31.
    Scored    broad_pit members, 2025-01-30 ~ 2026-08-11 (30-day embargo, the
              walk-forward's last stretch).
    Delay k   prediction from day t, return close[t+k+10]/open[t+k+1]-1 (entering
              k sessions late); Rank IC per day, mean over days, k = 0..5.
    List      each Friday, top N by prediction among members not in today's S&P 500
              (docs/forward_universe_sp500_20261005.txt). Return as above with
              k = 0 (Monday open) and the mean over k = 0..4 (acted on some day that
              week). Excess = within-day percentile among the same non-S&P members,
              minus 0.5, averaged over the list; and mean return minus the members'
              median. t across weeks (overlapping 10-day windows: read as a
              description). Turnover = share of names not on last week's list.
    Tails     added after the first run showed the top 20 at the median: the same
              Friday percentile excess (k = 0) by score decile among non-S&P
              members, and for the bottom 20 / 50. Where in the ordering the
              Rank IC comes from decides what form a weak reference can take.

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\ml_picklist_design.py --train   # ~15 min, caches predictions
    .\.venv\Scripts\python.exe scripts\ml_picklist_design.py           # analysis only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ml_picklist_design")

QLIB_DIR = str(Path.home() / ".qlib" / "qlib_data" / "us_data_pit")
CACHE = Path.home() / ".qlib" / "research" / "ml_picklist_preds.parquet"
OUT = REPO / "docs" / "ml_picklist_design.json"
MARKET = "broad_pit"
TRAIN = ("2016-01-01", "2024-12-31")
TEST = ("2025-01-30", "2026-08-11")
HORIZON = 10
MAX_DELAY = 5
LIST_SIZES = (20, 50)


def train_and_predict() -> pd.Series:
    from qlib.data.dataset import DatasetH
    from qlib.contrib.model.gbdt import LGBModel

    from us_qlib_handler import MAX_ABS_LABEL, Alpha158US
    from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity
    from us_train_qlib_model import set_seeds

    set_seeds()
    handler = Alpha158US(
        start_time=TRAIN[0], end_time=TEST[1], fit_start_time=TRAIN[0], fit_end_time=TRAIN[1],
        instruments=MARKET, label_horizon=HORIZON, label_mode="return",
        learn_processors=[
            {"class": "MaskExtremeLabel", "module_path": "us_qlib_handler", "kwargs": {"max_abs": MAX_ABS_LABEL}},
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
    )
    dataset = DatasetH(handler=handler, segments={"train": TRAIN, "test": TEST})
    model = LGBModel(**LGB_PARAMS)
    fit_fixed_capacity(model, dataset, DEFAULT_FIXED_TREES)
    pred = model.predict(dataset, segment="test")
    pred.name = "score"
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pred.to_frame().to_parquet(CACHE)
    logger.info("cached %d predictions to %s", len(pred), CACHE)
    return pred


def forward_returns(prices: pd.DataFrame, k: int) -> pd.DataFrame:
    """close[t+k+H] / open[t+k+1] - 1, as a [datetime x instrument] frame."""
    o, c = prices["open"], prices["close"]
    return c.shift(-(k + HORIZON)) / o.shift(-(k + 1)) - 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DIR, region=REG_US)
    pred = train_and_predict() if args.train or not CACHE.exists() else pd.read_parquet(CACHE)["score"]
    scores = pred.unstack("instrument")        # [datetime x instrument]
    scores.index = pd.to_datetime(scores.index)

    end_pad = (pd.Timestamp(TEST[1]) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    raw = D.features(list(scores.columns), ["$open", "$close"], start_time=TEST[0], end_time=end_pad)
    prices = {
        "open": raw["$open"].unstack("instrument"),
        "close": raw["$close"].unstack("instrument"),
    }
    for key in prices:
        prices[key].index = pd.to_datetime(prices[key].index)
        prices[key] = prices[key].reindex(columns=scores.columns)

    def rets(k: int) -> pd.DataFrame:
        r = forward_returns(prices, k).reindex(scores.index)
        return r.where(r.abs() <= 2.0)          # MaskExtremeLabel's 200%

    # 1. Delay decay of the whole ordering.
    decay = {}
    for k in range(MAX_DELAY + 1):
        r = rets(k)
        ic = scores.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
        decay[k] = {"rank_ic": round(float(ic.mean()), 4),
                    "t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2), "days": int(len(ic))}
        logger.info("delay %d: %s", k, decay[k])

    # 2. Weekly top-N lists outside the S&P 500.
    sp = {s.strip() for s in (REPO / "docs" / "forward_universe_sp500_20261005.txt").read_text().splitlines() if s.strip()}
    non_sp = [c for c in scores.columns if c not in sp]
    fridays = scores.index[scores.index.to_series().dt.dayofweek == 4]
    r_by_k = {k: rets(k)[non_sp] for k in range(5)}
    lists = {}
    for n in LIST_SIZES:
        rows, prev = [], None
        for day in fridays:
            s = scores.loc[day, non_sp].dropna()
            if len(s) < 500:
                continue
            top = list(s.nlargest(n).index)
            row = {"date": str(day.date()), "turnover": None if prev is None else len(set(top) - prev) / n}
            for label, ks in (("monday", [0]), ("week_avg", range(5))):
                pct, exc = [], []
                for k in ks:
                    r = r_by_k[k].loc[day, s.index].dropna()
                    if len(r) < 500:
                        continue
                    p = r.rank(pct=True)
                    picked = [x for x in top if x in r.index]
                    pct.append(float(p[picked].mean() - 0.5))
                    exc.append(float(r[picked].mean() - r.median()))
                row[label] = (np.mean(pct), np.mean(exc)) if pct else (np.nan, np.nan)
            rows.append(row)
            prev = set(top)
        df = pd.DataFrame(rows)
        out = {"weeks": int(len(df)),
               "mean_turnover": round(float(df["turnover"].dropna().mean()), 3)}
        for label in ("monday", "week_avg"):
            pct = df[label].map(lambda v: v[0]).dropna()
            exc = df[label].map(lambda v: v[1]).dropna()
            half = len(pct) // 2
            out[label] = {
                "percentile_excess": round(float(pct.mean()), 4),
                "t": round(float(pct.mean() / pct.std() * np.sqrt(len(pct))), 2),
                "weeks_positive": round(float((pct > 0).mean()), 3),
                "halves": [round(float(pct.iloc[:half].mean()), 4), round(float(pct.iloc[half:].mean()), 4)],
                "mean_return_minus_median": round(float(exc.mean()), 4),
            }
        lists[f"top{n}"] = out
        logger.info("top %d: %s", n, out)

    # 3. Where the ordering's edge sits: deciles and the bottom of the list.
    r0 = r_by_k[0]
    dec = {d: [] for d in range(10)}
    bottom = {n: [] for n in LIST_SIZES}
    for day in fridays:
        s = scores.loc[day, non_sp].dropna()
        r = r0.loc[day, s.index].dropna()
        s = s[r.index]
        if len(s) < 500:
            continue
        p = r.rank(pct=True) - 0.5
        q = pd.qcut(s.rank(method="first"), 10, labels=False)
        for d in range(10):
            dec[d].append(float(p[q == d].mean()))
        for n in LIST_SIZES:
            bottom[n].append(float(p[s.nsmallest(n).index].mean()))

    def describe(v: list[float]) -> dict:
        a = np.array(v)
        return {"percentile_excess": round(float(a.mean()), 4),
                "t": round(float(a.mean() / a.std(ddof=1) * np.sqrt(len(a))), 2),
                "weeks_positive": round(float((a > 0).mean()), 3)}

    tails = {"deciles_lowest_first": [describe(dec[d]) for d in range(10)],
             **{f"bottom{n}": describe(bottom[n]) for n in LIST_SIZES}}
    logger.info("tails: %s", tails)

    result = {"model": {"train": TRAIN, "test": TEST, "market": MARKET, "trees": 60},
              "tails_outside_sp500": tails,
              "delay_decay": decay, "weekly_lists_outside_sp500": lists,
              "non_sp_members_scored": len(non_sp)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
