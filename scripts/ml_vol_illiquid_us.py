r"""Does the ML score rank better among high-volatility, thinly traded names? Confirmation on 2019-2021 predictions.

Why test this / what came before
--------------------------------
scripts/ml_vol_liquidity_us.py (2026-10-18, ledger ml-vol-liq-better-us / ml-vol-liq-rank-us) replicated the
A-share finding "the model ranks better among high-volatility, liquid names" and it did not hold in the US. Its
reported-only numbers suggested the opposite on liquidity: IC by volatility third 0.027 / 0.017 / 0.082, and
illiquid half 0.080 against liquid half 0.030. The user asked to test "high volatility, thinly traded" instead.
That pattern was found on the 2022-01 ~ 2026-06 predictions, so testing it there would be a second look at the
same data (research-workflow 4.4). This uses a period no US test has used: new walk-forward predictions with
test segments 2019-01 ~ 2021-12 (the A-share confirmation did the same with 2023-2024).

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- Everything in ml-vol-liq-better-us, on 2022-01 ~ 2026-06 (numbers above; the pool there was all predicted
  names, adjusted prices).
- No prediction for any test day before 2022-01-30 has ever been produced in this repo.

Definitions
-----------
Predictions   the production walk-forward recipe (us_walk_forward.py / ml_put_horizon.train: Alpha158US, broad_pit,
              label 10, 60 trees, embargo 30, 6-month steps) with train start 2016-01-01, first train end
              2018-12-31, last test end 2021-12-31 -> 6 windows, test days 2019-01-30 ~ 2021-12-31. Training spans
              are shorter (3-5.5 years) than in production; that weakens the model, it does not bias the subset
              comparison. Kept at ~/.qlib/research/ml_vol_illiquid_preds.parquet.
Pool          each test day: names with a prediction and raw close >= $5 (the production rule, us_ml_publish
              MIN_LAST_CLOSE). Raw close = adjusted close x yfinance split ratios dated after the day (as
              ml_put_horizon), because a later reverse split lifts collapsed names over the floor on adjusted
              prices -- and those are thinly traded names, the very subset under test. Names whose split history
              cannot be fetched are treated as unsplit and counted.
Predicted vol mean of the annualised std of daily returns over 5 / 20 / 60 sessions; "high" = the day's top third.
Liquidity     20-session mean of close x volume; "thin" = below the day's pool median.
S / R         S = high vol AND thin; R = the rest of the pool.
Return        r10 = close[T+10] / open[T+1] - 1 (adjusted), |r10| > 200% masked.
Statistic     daily Spearman(score, r10) inside S and inside R (days with >= 30 names in each); NW t, lag 9.
              Windows = the 6 test segments; halves = test days before / from the median test date.

Pre-registered criteria (written 2026-10-18, before the 2019-2021 predictions exist)
------------------------------------------------------------------------------------
Family of 2, Holm (one-sided, larger t first: 2.24 / 1.96, stop at the first failure):
    W1  S ranks better than R: mean IC(S) - IC(R) > 0, NW t over its threshold.
    W2  S ranks at all: mean IC(S) > 0, NW t over its threshold.
An item passes only if also >= 4/6 windows positive and both halves positive.

Reported but not used to decide
-------------------------------
IC(R); volatility thirds and liquidity halves alone; mean size of S; inside S the lowest / highest score
quintile's 10-day within-day percentile; the A-share subset (high vol AND liquid) on these new predictions; the
same S / R on the 2022-2026 predictions with the raw-close pool; split-fetch failures.

Decided in advance
------------------
- W1 and W2 pass -> propose to the user a tag "high volatility, thinly traded (ML more reliable)" on the US
  report's ML bottom-10 section, with a forward review; nothing changes without the user.
- only W2 passes -> a sentence in docs/ml-findings.md; no tag.
- W2 fails -> closed; the 2022-2026 pattern was that period's.

Usage
-----
    .venv\Scripts\python scripts\ml_vol_illiquid_us.py --train          # 6 windows, ~1.5-2 hours
    .venv\Scripts\python scripts\ml_vol_illiquid_us.py --fetch-splits   # yfinance split history
    .venv\Scripts\python scripts\ml_vol_illiquid_us.py --report
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ml_vol_illiquid_us")

QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "us_data_pit"
RESEARCH = Path.home() / ".qlib" / "research"
PREDS = RESEARCH / "ml_vol_illiquid_preds.parquet"
SPLITS = RESEARCH / "ml_vol_illiquid_splits.json"
OLD_PREDS = RESEARCH / "ml_put_horizon_preds.parquet"
OLD_SPLITS = RESEARCH / "ml_put_horizon_splits.json"
OUT = REPO / "docs" / "ml_vol_illiquid_us.json"

MARKET = "broad_pit"
TRAIN_START, FIRST_TRAIN_END, LAST_TEST_END = "2016-01-01", "2018-12-31", "2021-12-31"
STEP_MONTHS, EMBARGO_DAYS = 6, 30
MIN_RAW_CLOSE = 5.0
HOLM = (2.24, 1.96)
MIN_WINDOWS = 4
MIN_NAMES = 30
NW_LAG = 9
MAX_ABS_RETURN = 2.0


def train() -> None:
    import qlib
    from qlib.constant import REG_US
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    from us_qlib_handler import MAX_ABS_LABEL, Alpha158US
    from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity
    from us_train_qlib_model import set_seeds
    from us_walk_forward import build_windows

    qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
    windows = build_windows(FIRST_TRAIN_END, LAST_TEST_END, STEP_MONTHS, EMBARGO_DAYS, TRAIN_START)
    logger.info("%d windows", len(windows))
    parts = []
    for w in windows:
        set_seeds()
        (tr0, tr1), (te0, te1) = w["train"], w["test"]
        logger.info("window %d train %s..%s test %s..%s", w["index"], tr0, tr1, te0, te1)
        handler = Alpha158US(
            start_time=tr0, end_time=te1, fit_start_time=tr0, fit_end_time=tr1,
            instruments=MARKET, label_horizon=10, label_mode="return",
            learn_processors=[
                {"class": "MaskExtremeLabel", "module_path": "us_qlib_handler", "kwargs": {"max_abs": MAX_ABS_LABEL}},
                {"class": "DropnaLabel"},
                {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
            ],
        )
        dataset = DatasetH(handler=handler, segments={"train": (tr0, tr1), "test": (te0, te1)})
        model = LGBModel(**LGB_PARAMS)
        fit_fixed_capacity(model, dataset, DEFAULT_FIXED_TREES)
        pred = model.predict(dataset, segment="test")
        parts.append(pred.to_frame("score").assign(window=w["index"]))
        logger.info("window %d: %d predictions", w["index"], len(pred))
        del handler, dataset, model
    out = pd.concat(parts)
    RESEARCH.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PREDS)
    logger.info("cached %d predictions to %s", len(out), PREDS)


def fetch_splits() -> None:
    import yfinance as yf

    symbols = sorted(pd.read_parquet(PREDS).index.get_level_values("instrument").unique())
    splits: dict[str, list] = {}
    failed: list[str] = []
    for i in range(0, len(symbols), 100):
        chunk = symbols[i:i + 100]
        df = yf.download(chunk, start="2019-01-01", actions=True, auto_adjust=True,
                         progress=False, group_by="ticker", threads=True)
        for s in chunk:
            try:
                sub = df[s] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                failed.append(s)
                continue
            if sub["Close"].dropna().empty:
                failed.append(s)
                continue
            sp = sub["Stock Splits"].fillna(0)
            sp = sp[sp > 0]
            if len(sp):
                splits[s] = [(str(pd.Timestamp(d).date()), float(v)) for d, v in sp.items()]
        logger.info("splits: %d/%d, %d with splits, %d failed", min(i + 100, len(symbols)), len(symbols),
                    len(splits), len(failed))
    SPLITS.write_text(json.dumps({"splits": splits, "failed": failed, "symbols": len(symbols)}) + "\n")


# --------------------------------------------------------------------------- statistics

def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    var = u @ u / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else float("nan")


def summarize(series: pd.Series, windows: pd.Series, cut: pd.Timestamp) -> dict:
    s = series.dropna()
    per_window = s.groupby(windows.reindex(s.index)).mean()
    return {"mean": float(s.mean()), "nw_t": nw_t(s.to_numpy()), "days": int(len(s)),
            "windows_positive": int((per_window > 0).sum()), "windows": int(len(per_window)),
            "per_window": [round(float(v), 4) for v in per_window],
            "halves": [float(s[s.index < cut].mean()), float(s[s.index >= cut].mean())]}


def build_frame(preds: pd.DataFrame, splits: dict) -> pd.DataFrame:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    from ml_put_horizon import raw_factor

    qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
    dates = preds.index.get_level_values("datetime")
    inst = sorted(preds.index.get_level_values("instrument").unique())
    f = D.features(inst, ["$open", "$close", "$volume"],
                   start_time=(dates.min() - pd.Timedelta(days=120)).strftime("%Y-%m-%d"),
                   end_time=(dates.max() + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
    f.columns = ["open", "close", "volume"]
    close, opn, vol = (f[c].unstack(level="instrument").sort_index() for c in ("close", "open", "volume"))
    ret = close / close.shift(1) - 1
    pred_vol = sum(ret.rolling(w, min_periods=max(3, int(w * 0.8))).std() for w in (5, 20, 60)) / 3 * math.sqrt(252)
    liq = (close * vol).rolling(20, min_periods=15).mean()
    r10 = close.shift(-10) / opn.shift(-1) - 1
    r10 = r10.where(r10.abs() <= MAX_ABS_RETURN)
    raw_close = close * raw_factor(close.index, list(close.columns), splits)

    df = preds.copy()
    for name, wide in (("pred_vol", pred_vol), ("liq", liq), ("r10", r10), ("raw_close", raw_close)):
        df[name] = wide.stack().reindex(df.index)
    df = df.dropna(subset=["score", "pred_vol", "liq", "r10", "raw_close"])
    df = df[df["raw_close"] >= MIN_RAW_CLOSE]
    day = df.groupby(level="datetime")
    df["vol_rank"] = day["pred_vol"].rank(pct=True)
    df["liq_rank"] = day["liq"].rank(pct=True)
    df["r_pct"] = day["r10"].rank(pct=True) - 0.5
    return df


def daily_ic(g: pd.DataFrame) -> float:
    if len(g) < MIN_NAMES:
        return float("nan")
    return float(g["score"].rank().corr(g["r10"].rank()))


def ic_by(df: pd.DataFrame, mask_fn) -> pd.Series:
    return df.groupby(level="datetime").apply(lambda g: daily_ic(g[mask_fn(g)]))


def analyse(df: pd.DataFrame) -> dict:
    windows = df["window"].groupby(level="datetime").first()
    cut = windows.index[len(windows) // 2]
    in_s = lambda g: (g["vol_rank"] > 2 / 3) & (g["liq_rank"] < 0.5)  # noqa: E731
    ic_s, ic_r = ic_by(df, in_s), ic_by(df, lambda g: ~in_s(g))
    items = {"W1": summarize(ic_s - ic_r, windows, cut), "W2": summarize(ic_s, windows, cut)}
    reported = {"IC(R)": summarize(ic_r, windows, cut)["mean"],
                "IC(all)": summarize(ic_by(df, lambda g: g["score"] == g["score"]), windows, cut)["mean"],
                "mean size of S": float(df.groupby(level="datetime").apply(lambda g: in_s(g).sum()).mean()),
                "pool per day": float(df.groupby(level="datetime").size().mean())}
    for lo, hi, label in ((0, 1 / 3, "vol low third"), (1 / 3, 2 / 3, "vol middle third"), (2 / 3, 1.01, "vol top third")):
        reported[label] = summarize(ic_by(df, lambda g, lo=lo, hi=hi: (g["vol_rank"] > lo) & (g["vol_rank"] <= hi)),
                                    windows, cut)["mean"]
    reported["liquid half"] = summarize(ic_by(df, lambda g: g["liq_rank"] >= 0.5), windows, cut)["mean"]
    reported["thin half"] = summarize(ic_by(df, lambda g: g["liq_rank"] < 0.5), windows, cut)["mean"]
    a_share = lambda g: (g["vol_rank"] > 2 / 3) & (g["liq_rank"] >= 0.5)  # noqa: E731
    d = ic_by(df, a_share) - ic_by(df, lambda g: ~a_share(g))
    reported["A-share subset (high vol AND liquid) minus rest"] = {"mean": float(d.mean()), "nw_t": nw_t(d.dropna().to_numpy())}
    s_only = df[in_s(df)].copy()
    s_only["q"] = s_only.groupby(level="datetime")["score"].rank(pct=True)
    for label, mask in (("S lowest quintile", s_only["q"] <= 0.2), ("S highest quintile", s_only["q"] > 0.8)):
        daily = s_only[mask].groupby(level="datetime")["r_pct"].mean()
        reported[f"{label} 10-day percentile"] = {"mean": float(daily.mean()), "nw_t": nw_t(daily.to_numpy())}
    return {"items": items, "reported": reported, "halves_cut": str(cut.date()), "test_days": int(len(windows))}


def report() -> dict:
    split_info = json.loads(SPLITS.read_text())
    new = analyse(build_frame(pd.read_parquet(PREDS), split_info["splits"]))
    items = new["items"]
    order = sorted(items, key=lambda k: items[k]["nw_t"], reverse=True)
    stop = False
    for i, key in enumerate(order):
        it = items[key]
        ok = (not stop and it["mean"] > 0 and it["nw_t"] >= HOLM[i]
              and it["windows_positive"] >= MIN_WINDOWS and all(h > 0 for h in it["halves"]))
        it.update(threshold=HOLM[i], verdict="pass" if ok else "fail")
        stop = stop or not ok
    new["split_fetch"] = {"symbols": split_info["symbols"], "failed": len(split_info["failed"])}
    payload = {"test_2019_2021": new}
    if OLD_PREDS.exists() and OLD_SPLITS.exists():  # reported only: the period where the pattern was seen
        old = analyse(build_frame(pd.read_parquet(OLD_PREDS), json.loads(OLD_SPLITS.read_text())["splits"]))
        payload["seen_2022_2026_raw_close_pool"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_window"}
                                                    for k, v in old["items"].items()}
    OUT.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    print(json.dumps(payload, indent=1, default=float))
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("train", "fetch-splits", "report"):
        ap.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()
    if args.train:
        train()
    if args.fetch_splits:
        fetch_splits()
    if args.report:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
