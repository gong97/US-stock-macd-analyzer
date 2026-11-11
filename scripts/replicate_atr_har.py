r"""Replicating the A-share HAR result on US stocks: is the DSA next-day range more accurate with
HAR = (ATR5 + ATR20 + ATR60) / 3 than with ATR20?

Why test this
-------------
The DSA report shows a "next-day range" = latest close +/- 1 ATR (daily_stock_analysis src/recent_runup.py
compute_expected_range; ATR = mean true range of the last 20 sessions). The user reads it pre-market to judge
how far from the price a conditional order has to sit before it is "a bigger move than usual".
2026-11-10 in the A-share repo (Macd-Qlib-Analyzer scripts/atr_calibration.py), prompted by Barra's Bayesian
shrinkage (Factor Investing ch. 7.2), two widths were tested against ATR20:
  first registration (explore 2020~2026, 297 stocks): HAR QLIKE 11% better, t 17.0, 27/27 quarters, but the
    "bucket breach-gap shrinks >= 3 points" gate failed (1.6; the baseline gap was only 3.9) -> rejected;
    LR = (ATR20 + ATR250) / 2 clearly worse (over-shrinks: volatility persists far more than it reverts).
  second registration, HAR only, judged on the untouched 2011~2019 sample (300 stocks, 569k predictions):
    QLIKE +0.0097 (8%), t 15.28, 34/34 quarters, halves +0.0090 / +0.0105; state-bucket breach gap
    +5.1% -> -0.0%, level-bucket +8.7% -> +3.9%; breach rate 25.6% -> 24.5% -> confirmed (ledger atr-har there).
  The A-share DSA switched to HAR (daily_stock_analysis ccb021bd); the US DSA stayed on ATR20 until this
  replication, as decided in advance there. The user asked for this replication 2026-11-10.
ledger check ATR / volatility / range here: none. vol enters this repo only as a subset definition
(ml-vol-*), never as a forecast whose accuracy was scored.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above (the rules below are the A-share second registration's, copied; they were written
  after seeing the A-share explore result, which is why the A-share confirm sample was the evidence there --
  here the whole US sample is untouched).
- replicate_sr_levels.py used ATR20 on this same 300-name sample only as a distance unit; no next-day true range
  vs any ATR was ever computed in this repo.
- The --count-only smoke (row counts, no target read) is recorded below.

Definitions (differences from the A-share script are marked *)
--------------------------------------------------------------
    Sample    * the same 300 broad_pit members as replicate_gap_fill.py / replicate_sr_levels.py
                (seed 20261017, >= 600 member sessions); fully adjusted OHLCV from us_data (2015-01 on).
              * a prediction day counts only while the stock is a broad_pit member that day (point in time);
                ATR history may come from before membership.
    Sessions    rows with volume > 0 and high / low / close present.
    TR          TR_t = max(high - low, |high - prev close|, |low - prev close|); ATR_n(t) = mean of the last n TR
                (incl. t). A prediction needs 250 TR before it (ATR250 computable, for the state buckets).
    Target      y = TR_{t+1} (next row); next row > 5 calendar days later = resumption, dropped; y == 0 dropped.
    Forecasts   A20 = ATR20 (DSA now);  HAR = (ATR5 + ATR20 + ATR60) / 3;  LR = (ATR20 + ATR250) / 2 (listed only).
    Loss        QLIKE L(y, f) = y/f - ln(y/f) - 1.
    Buckets     state r = ATR20 / ATR250, quintiles within each day; level = ATR20 / close, quintiles within each
                day (Barra's cross-sectional version); days with < 50 predictions are left out of both.
    Breach      next high >= close_t + f or next low <= close_t - f.
    Statistic   d_t = day mean of [L(y, A20) - L(y, HAR)] (> 0 = HAR better); quarter means (quarters with < 20
                sessions dropped); t across quarters (same function as the A-share script). Halves = the
                quarter list split in two by count (as in the A-share script).
              * liquidity: each day the sample's predictions are ranked by trailing 20-session mean dollar volume
                (close x volume, incl. t); the top fifth stands in for the names the US DSA actually covers
                (the user's holdings and watchlist, mostly large and liquid).

Pre-registered rules (written 2026-11-10, before any US next-day true-range number was computed)
------------------------------------------------------------------------------------------------
Family of 1 (HAR vs A20), one-sided alpha 0.025. HAR replicates if ALL hold:
    1. quarterly t of d >= 1.96
    2. both halves' mean d > 0
    3. >= 8 valid quarters
    4. no worse calibration: for both bucketings (state r and level ATR20 / close), |lowest-bucket breach rate -
       highest-bucket breach rate| of HAR <= that of A20
  * 5. the top-liquidity fifth's mean d > 0 (direction only; added because the US DSA covers liquid names while
       broad_pit is mostly small and mid caps)

Reported only
-------------
- Per bucket (state, level) and per forecast: mean y / f, sd of ln(y / f), breach rate up / down / any,
  sd of (close_{t+1} - close_t) / f, 5-session high-low / f.
- Whole-sample breach rates for A20 / HAR / LR; LR's d and t; the top-liquidity fifth's d, t and breach rates.
- Dropped counts (resumption, y == 0).

Decided in advance
------------------
- Replicates -> the US DSA next-day range switches to HAR as well (compute_expected_range(method="har") for both
  markets), and its note states HAR's breach rate on this sample (the top-liquidity fifth's rate if it differs by
  >= 2 points, since that is what the report covers); ledger atr-har-us confirmed; forward review atr-har-us-forward
  (same statistic, prediction days 2026-11-11 ~ 2027-04-30, due 2027-05-20, alongside the A-share one).
- Does not replicate -> the US range stays ATR20; the US note gets A20's breach rate on this sample instead
  (descriptive, so "+/-1 ATR" has a frequency to read against); the A-share decision is not reopened.

Smoke (--count-only, run while writing these rules; no target size read)
------------------------------------------------------------------------
300 stocks, 2,477 sessions (2016-12-29 ~ 2026-11-05, 41 quarters), 538,865 predictions; dropped 129 resumptions
and 530 with y == 0; median 219 predictions per day, every day >= 50 (no day missing from the buckets).
Predictions start at 2016-12-29, not 2016-01, because ATR250 needs 250 sessions after the 2015-01 data start.

Result (2026-11-10; 300 stocks, 538,865 predictions, 2016-12-29 ~ 2026-11-05)
--------------------------------------------------------------------------
**HAR replicates (all six hold). The US DSA next-day range switches to HAR (daily_stock_analysis 4352604b).**
    QLIKE gain d +0.0080 (7% of A20's mean 0.122), quarterly t +12.12 >= 1.96, 39/40 quarters positive,
    halves +0.0099 / +0.0061
    state-bucket breach gap  A20 +6.4% -> HAR +1.3% (no worse)
    level-bucket breach gap  A20 +7.5% -> HAR +6.8% (no worse, barely smaller)
    top-liquidity fifth      d +0.0074, t +10.64, 40/40 quarters positive
Reported only:
- Breach rate: A20 25.7% (up 13.4%, down 12.6%), HAR 24.7% (up 12.9%, down 12.1%), LR 24.6%. Top-liquidity
  fifth: A20 26.7%, HAR 26.2% (1.5 points from the whole sample, < 2 -> the note uses 24.7%).
- Next TR / f by state bucket (quiet -> agitated): A20 1.10 / 1.07 / 1.03 / 0.99 / 0.95, HAR 1.02 / 1.04 / 1.02 /
  1.00 / 0.98, LR 0.83 -> 1.12 (over-shrinks, as in A-shares; LR d -0.0152, t -6.68).
- By level bucket (ATR20 / close): A20 1.07 -> 0.97, HAR 1.05 -> 0.95; breach A20 28.9% -> 21.4%, HAR 27.3% -> 20.6%.
  The cross-sectional bias (low-volatility names under-predicted) is barely touched by HAR here (A-shares: halved).
Reading: same as A-shares. ATR20 under-predicts the next day for names quieter than their own norm by about 10%;
averaging 5/20/60 removes most of it. Report effect: quiet names get a slightly wider range, agitated ones slightly
narrower; overall about 1 day in 4 touches the range either way.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_atr_har.py --count-only
    .venv/Scripts/python scripts/replicate_atr_har.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

OUTPUT = REPO / "docs" / "replicate_atr_har.json"
SIGNAL_START = pd.Timestamp("2016-01-01")
BASE, CAND = "A20", "HAR"
FORECASTS = ("A20", "HAR", "LR")
HIST = 250
MAX_GAP_CAL_DAYS = 5
N_BUCKETS, MIN_STOCKS_PER_DAY = 5, 50
MIN_DAYS_PER_Q, MIN_QUARTERS = 20, 8
T_MIN = 1.96
LIQ_WINDOW = 20


# ---------------------------------------------------------------- data

def stock_rows(sym: str, df: pd.DataFrame, member: pd.Series) -> pd.DataFrame:
    h, l, c, v = (df[k].astype(float) for k in ("high", "low", "close", "volume"))
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = np.nan
    atr = {n: tr.rolling(n, min_periods=n).mean() for n in (5, 20, 60, HIST)}
    out = pd.DataFrame({
        "code": sym, "date": df.index, "close": c.to_numpy(),
        "A20": atr[20].to_numpy(),
        "HAR": ((atr[5] + atr[20] + atr[60]) / 3).to_numpy(),
        "LR": ((atr[20] + atr[HIST]) / 2).to_numpy(),
        "r": (atr[20] / atr[HIST]).to_numpy(),
        "dvol": (c * v).rolling(LIQ_WINDOW, min_periods=LIQ_WINDOW).mean().to_numpy(),
        "y": tr.shift(-1).to_numpy(),
        "hi1": h.shift(-1).to_numpy(), "lo1": l.shift(-1).to_numpy(), "c1": c.shift(-1).to_numpy(),
        "range5": (h[::-1].rolling(5).max()[::-1].shift(-1) - l[::-1].rolling(5).min()[::-1].shift(-1)).to_numpy(),
        "member": member.reindex(df.index).fillna(False).to_numpy(dtype=bool),
    })
    nxt = pd.Series(df.index, index=df.index).shift(-1)
    out["gap_days"] = ((nxt - pd.Series(df.index, index=df.index)).dt.days).to_numpy()
    keep = out["date"].ge(SIGNAL_START) & out["member"]
    out = out[keep & out[list(FORECASTS)].gt(0).all(axis=1) & out["y"].notna() & out["r"].notna()]
    return out.drop(columns="member").reset_index(drop=True)


def load_rows() -> pd.DataFrame:
    from replicate_gap_fill import load, sample_symbols

    w = load()
    parts = []
    for sym in sample_symbols(w):
        df = pd.DataFrame({f: w[f][sym] for f in ("high", "low", "close", "volume")})
        df = df.dropna(subset=["high", "low", "close"])
        df = df[df["volume"] > 0]
        if len(df) < HIST + 20:
            continue
        p = stock_rows(sym, df, w["member"][sym])
        if not p.empty:
            parts.append(p)
    return pd.concat(parts, ignore_index=True)


def clean(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    resumed = rows["gap_days"] > MAX_GAP_CAL_DAYS
    zero = ~resumed & (rows["y"] <= 0)
    info = {"rows_raw": int(len(rows)), "dropped_resumed": int(resumed.sum()), "dropped_zero_tr": int(zero.sum())}
    out = rows[~resumed & ~zero].copy()
    info.update(rows=int(len(out)), stocks=int(out["code"].nunique()), days=int(out["date"].nunique()),
                first=str(out["date"].min().date()), last=str(out["date"].max().date()))
    return out, info


# ---------------------------------------------------------------- statistics

def across(values: list[float]) -> dict:
    n = len(values)
    m = sum(values) / n if n else float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1)) if n > 1 else float("nan")
    return {"n": n, "mean": m, "t": m / (sd / math.sqrt(n)) if sd and sd > 0 else float("nan"),
            "positive": sum(x > 0 for x in values)}


def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    z = y / f
    return z - np.log(z) - 1.0


def add_buckets(rows: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    size = rows.groupby("date")[col].transform("size")
    rank = rows.groupby("date")[col].rank(method="first", pct=True)
    b = np.ceil(rank * N_BUCKETS).clip(1, N_BUCKETS)
    rows[name] = np.where(size >= MIN_STOCKS_PER_DAY, b, np.nan)
    return rows


def breach(rows: pd.DataFrame, f: str) -> tuple[pd.Series, pd.Series]:
    return rows["hi1"] >= rows["close"] + rows[f], rows["lo1"] <= rows["close"] - rows[f]


def bucket_table(rows: pd.DataFrame, bucket: str) -> dict:
    out = {}
    for f in FORECASTS:
        up, dn = breach(rows, f)
        g = pd.DataFrame({"b": rows[bucket], "ratio": rows["y"] / rows[f], "logr": np.log(rows["y"] / rows[f]),
                          "up": up, "dn": dn, "any": up | dn,
                          "bstat": (rows["c1"] - rows["close"]) / rows[f],
                          "r5": rows["range5"] / rows[f]}).dropna(subset=["b"])
        agg = g.groupby("b").agg(n=("ratio", "size"), ratio=("ratio", "mean"), logr_sd=("logr", "std"),
                                 up=("up", "mean"), dn=("dn", "mean"), any=("any", "mean"),
                                 bstat_sd=("bstat", "std"), r5=("r5", "mean"))
        out[f] = {str(int(k)): {kk: float(vv) for kk, vv in v.items()} for k, v in agg.to_dict("index").items()}
    return out


def gap(rows: pd.DataFrame, f: str, bucket: str) -> float:
    up, dn = breach(rows, f)
    hit = up | dn
    return float(hit[rows[bucket] == 1].mean() - hit[rows[bucket] == N_BUCKETS].mean())


def d_stats(rows: pd.DataFrame, cand: str) -> dict:
    y = rows["y"].to_numpy()
    gain = qlike(y, rows[BASE].to_numpy()) - qlike(y, rows[cand].to_numpy())
    daily = pd.Series(gain, index=rows["date"]).groupby(level=0).mean()
    q = pd.PeriodIndex(daily.index, freq="Q")
    qcount = daily.groupby(q).size()
    qmean = daily.groupby(q).mean()[qcount >= MIN_DAYS_PER_Q]
    s = across(qmean.tolist())
    half = len(qmean) // 2
    return {"d_mean": float(daily.mean()), "n_q": s["n"], "t": s["t"], "q_positive": s["positive"],
            "first": float(qmean.iloc[:half].mean()) if half else float("nan"),
            "second": float(qmean.iloc[half:].mean()) if half else float("nan"),
            "base_qlike": float(qlike(y, rows[BASE].to_numpy()).mean())}


def overall_breach(rows: pd.DataFrame) -> dict:
    out = {}
    for f in FORECASTS:
        up, dn = breach(rows, f)
        out[f] = {"up": float(up.mean()), "dn": float(dn.mean()), "any": float((up | dn).mean())}
    return out


def analyse(rows: pd.DataFrame) -> dict:
    rows = add_buckets(rows, "r", "rbin")
    rows["level"] = rows["A20"] / rows["close"]
    rows = add_buckets(rows, "level", "lbin")
    rows = add_buckets(rows, "dvol", "liqbin")
    top = rows[rows["liqbin"] == N_BUCKETS]
    har = d_stats(rows, CAND)
    har.update(gap_state_base=gap(rows, BASE, "rbin"), gap_state_har=gap(rows, CAND, "rbin"),
               gap_level_base=gap(rows, BASE, "lbin"), gap_level_har=gap(rows, CAND, "lbin"))
    checks = {"t": bool(har["t"] == har["t"] and har["t"] >= T_MIN),
              "halves": bool(har["first"] > 0 and har["second"] > 0),
              "quarters": bool(har["n_q"] >= MIN_QUARTERS),
              "no_worse_state": bool(abs(har["gap_state_har"]) <= abs(har["gap_state_base"])),
              "no_worse_level": bool(abs(har["gap_level_har"]) <= abs(har["gap_level_base"])),
              "top_liquidity_d": None}
    top_stats = d_stats(top, CAND)
    checks["top_liquidity_d"] = bool(top_stats["d_mean"] > 0)
    return {"har": har, "checks": checks, "pass": all(checks.values()),
            "listed": {"lr": d_stats(rows, "LR"), "top_liquidity": {**top_stats, "breach": overall_breach(top),
                                                                     "n": int(len(top))}},
            "by_state": bucket_table(rows, "rbin"), "by_level": bucket_table(rows, "lbin"),
            "breach_overall": overall_breach(rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()
    if OUTPUT.exists() and not args.count_only:
        print(f"{OUTPUT} exists: the test runs once.")
        return 1

    rows, info = clean(load_rows())
    if args.count_only:
        print(json.dumps(info))
        days = rows.groupby("date").size()
        print(f"predictions per day: median {int(days.median())}, days >= {MIN_STOCKS_PER_DAY}: "
              f"{int((days >= MIN_STOCKS_PER_DAY).sum())} / {len(days)}; quarters "
              f"{pd.PeriodIndex(days.index, freq='Q').nunique()}")
        return 0

    res = analyse(rows)
    res["info"] = info
    h = res["har"]
    print(f"HAR vs A20: d {h['d_mean']:+.4f} (A20 mean QLIKE {h['base_qlike']:.3f}), t {h['t']:+.2f}, "
          f"{h['q_positive']}/{h['n_q']} quarters, halves {h['first']:+.4f} / {h['second']:+.4f}")
    print(f"state gap A20 {h['gap_state_base']:+.1%} -> HAR {h['gap_state_har']:+.1%}; "
          f"level gap A20 {h['gap_level_base']:+.1%} -> HAR {h['gap_level_har']:+.1%}")
    tl = res["listed"]["top_liquidity"]
    print(f"top-liquidity fifth: d {tl['d_mean']:+.4f}, t {tl['t']:+.2f}, n {tl['n']}")
    print("breach: " + ", ".join(f"{f} {v['any']:.1%}" for f, v in res["breach_overall"].items())
          + " | top fifth: " + ", ".join(f"{f} {v['any']:.1%}" for f, v in tl["breach"].items()))
    lr = res["listed"]["lr"]
    print(f"LR (listed): d {lr['d_mean']:+.4f}, t {lr['t']:+.2f}")
    print(f"checks {res['checks']} -> {'REPLICATES' if res['pass'] else 'does not replicate'}")
    OUTPUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
