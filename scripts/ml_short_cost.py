r"""Does shorting the ML bottom-10 small/mid caps for 10 sessions, hedged with IWM, pay after spread and borrow cost (mean, not median)?

Why test this / what came before
--------------------------------
2026-11-09: the user asked for a cost re-check of the US conclusions, as was
just done for A-shares (Macd-Qlib-Analyzer scripts/warning_sell_value.py and
warning_sell_value_cap.py: a confirmed "avoid" signal does not by itself say
that acting on it pays once costs are paid; there, three of seven did not).
Every US research result so far is a cost-free relative return
(docs/book-notes/chan-quantitative-trading.md, section 1).

Most US signals cost nothing to act on: the user holds no US stocks
(us_valuation_holdings.txt is empty), so skill4 and the rest only mean "don't
buy". reversal-us-broad needs no new run: its mean-relative excess is already
about 0 (-0.01%) before costs. The one signal that would be traded is the
daily report's "Small/Mid-Cap ML Bottom 10", shown "with market data for a
short decision" (us_ml_avoid.py). Puts on it were closed by
ml-avoid-h21 / -h42 (2026-10-07). The user says they will short stocks later
but is not ready yet; this answers, before then, whether a 10-session short
of the list pays at all, and up to what borrow fee.

A short loses on the right tail: one squeeze can cost more than many names
earn. So the statistic is the mean P&L, not a median or a percentile (the
same reason the A-share sell test used the mean).

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
From docs/ml_put_horizon.json (2026-10-07), the same 202 weekly lists and
predictions as below, H = 10 positive control:
- list minus pool percentile -0.0700 (NW t -4.46), 64% of weeks negative,
  halves -0.0885 / -0.0514; by year 2022 -0.093 ... 2026 -0.082
- the list's mean raw return close[d+10]/open[d+1]-1 = -2.14%, -2.15% against
  the pool median; |r| > 200% were masked in those numbers
- at H = 21: list return quantiles 5% -48%, 25% -23%, 50% -6.7%; median RV60
  of listed names 117% a year
Also seen: 2025-01 ~ 2026-08 single-model numbers (-0.183, about -9.3% vs the
median) quoted in ml_put_horizon.py; walk-forward Rank IC on broad_pit.
Nothing has been computed against IWM, with any cost, or without the 200%
mask. No borrow-fee data has been looked at for any name.

Definitions
-----------
    Lists        exactly as scripts/ml_put_horizon.py (its "Definitions"):
                 registered walk-forward predictions on broad_pit, 9 windows,
                 test 2022-01-30 ~ 2026-06-30; list day d = last session of
                 each calendar week; universe = broad_pit members on d outside
                 today's S&P 500, raw close >= $5; list = the 10 lowest scores
                 with raw close >= $10. Reuse its cached predictions and split
                 history (~/.qlib/research/ml_put_horizon_preds.parquet,
                 ml_put_horizon_splits.json); retrain with its --train only
                 if the cache is gone, and say so in the output.
    Trade        sell short at open[d+1], buy to cover at close[d+10] (the
                 model's own label horizon); at the same prices buy IWM for
                 the same dollar amount and sell it. Adjusted prices, so the
                 dividends a short owes are already inside the stock return.
    Gross        g = r_IWM - r_name, r = close[d+10]/open[d+1] - 1.
                 NO mask on large |r|: the right tail is the risk being
                 measured. A name with no close at d+10 (delisted, halted)
                 is dropped, as in ml_put_horizon; this favours the long side
                 of the trade, i.e. it understates the short's P&L when the
                 delisting is a collapse and overstates it after a buyout.
                 Count both kinds from the data (last close vs open[d+1]).
    Spread cost  round trip on the stock, by the name's median daily dollar
                 volume over the 20 sessions to d (close x volume, adjusted
                 data): < $5M 0.60%; $5-20M 0.30%; $20-100M 0.15%;
                 >= $100M 0.08%. Plus IWM 0.02% round trip and SEC fee
                 0.003% on each sale (short sale and IWM sale). Commission 0.
                 These are assumed half-spreads x 2 for retail size, written
                 before any spread data was looked at.
    Borrow cost  annual fee f x 14 / 360 (10 sessions ~ 14 calendar days).
                 Primary f = 5%; also 0.5% (general collateral) and 20%
                 (hard to borrow). Free data has no fee history.
    Net          n = g - spread cost - borrow cost (f = 5%).
    Statistic    per list: equal-weight mean of n over the listed names with
                 a return; weeks with < 5 such names dropped. Quarter of a
                 week = calendar quarter of d.
    t            Newey-West (Bartlett) on the weekly means, lag 2 (10-session
                 holds overlap 2 later weeks).
    Null         common-shift permutation as in ml_put_horizon: each week's
                 real list scored on the IWM-hedged net returns of the week k
                 later, circular over the weeks, one k for all weeks, every
                 |k| >= 21 weeks once. Threshold = 97.5th percentile of the
                 null t, never below 1.96. This asks for more than "mean > 0":
                 the list must beat a random week's list of the same names
                 (small caps lag IWM or not, for reasons that are not the
                 model).
    Halves       first and second half of the weeks in date order.

Pre-registered criteria (written 2026-11-09, before anything against IWM, with any cost, or unmasked was computed)
------------------------------------------------------------------------------------------------------------------
Family of 1 (ml-short-cost). Passes when ALL hold:
  1. mean weekly net n (f = 5%) > 0 and its NW t >= the threshold above;
  2. >= 60% of quarters with a positive mean net (quarters with >= 5 weeks);
  3. both halves positive;
  4. >= 8 such quarters.

Reported but not used to decide
-------------------------------
- Break-even borrow fee: the f at which the mean net is 0, overall, by half,
  by year. This is the number to hold a broker's quoted fee against.
- Net at f = 0.5% and 20%; at 2 x the spread costs; gross g.
- Unhedged short (-r_name - costs), and n with |r| > 200% masked (to compare
  with the numbers already seen).
- The tail: worst single-name n, share of total P&L lost to the worst 1% and
  5% of name-weeks, worst week, max drawdown of the cumulative weekly mean,
  how many name-weeks lost more than 50% / 100%.
- By year; by spread tier; delisted-collapse vs buyout counts.
- Names flagged at the time by us_ml_avoid's squeeze rules where computable
  from data on d (days to cover needs short interest history, which free
  data lacks: say so rather than approximate).

Biases, stated before running
-----------------------------
- broad_pit holds only names still listed today (ml_put_horizon's note):
  stocks that collapsed and delisted are missing, which understates the short.
- No borrow availability: a name may not have been borrowable at any fee.
  Hard-to-borrow names are likely over-represented in this list (small, high
  volatility, falling). The 20% line is a floor for those, not a ceiling.
- Spread tiers are assumptions, not measurements; 2 x is listed.
- Same predictions and weeks as the H = 10 control already seen: this is a
  cost re-check of a known gross lag, not a fresh test of the ranking.

Decided in advance
------------------
- Pass -> the report's ML bottom-10 section gets one line: the historical
  mean 10-session net short return after costs at f = 5%, and the break-even
  borrow fee ("check the broker's fee; above X%, a short did not pay on
  average"). Nothing is scored; ml-avoid-forward still decides whether the
  list stays at all. Before the user's first real short, the same rule on
  the forward weeks is added to that review.
- Fail, gross g > 0 -> the section says the lag does not survive spread and
  borrow on average: avoid-only, not a short list. The line closes for 10
  sessions; other horizons, other list sizes or costs are new hypotheses.
- Gross g <= 0 -> as above, and note that the percentile lag does not show up
  as a hedged return (as with the A-share right-tail cases).

Handoff (written on a machine without the US data)
--------------------------------------------------
Only these rules were written here. The code is to be written on the machine
that holds ~/.qlib/qlib_data/us_data_pit and the ml_put_horizon caches, where
it can be smoke-run on real data. Import the list-building pieces from
scripts/ml_put_horizon.py rather than copying them. IWM: yfinance auto-adjusted
daily open/close for 2022-01 ~ 2026-07, cached next to the other caches.
Volume for the dollar-volume tiers: the qlib $volume field. Any change to
these definitions found necessary while coding goes into an "Amendment"
section here, dated, before the first number against IWM is computed, and
into the ledger note. Output: docs/ml_short_cost.json; then the ledger entry
gets status, numbers and decided date in the same sitting.

Amendment (2026-11-10, written while coding, before any number against IWM was computed)
-----------------------------------------------------------------------------------------
1. Weeks. ml_put_horizon kept a week only if close[d+42] existed (its longest
   horizon), which is why it had 202 weeks. Here a week needs only close[d+10]
   (this test's horizon), so the last few weeks before the data end are added;
   the lists are built by the same code path and are identical for the weeks
   both have. The output reports how many weeks are shared with the 202.
   A week whose open[d+1] or close[d+10] date is missing from the IWM data is
   dropped whole.
2. "Share of total P&L lost to the worst 1% / 5% of name-weeks" is reported as
   the sum of n over those name-weeks, the sum over all name-weeks, and the sum
   without them (a ratio is meaningless when the total is near 0 or negative).
3. Squeeze flags computable from data on d: only us_ml_avoid's "thin trading"
   (20-day mean dollar volume < $2M). "squeeze risk" needs short-interest
   history and "earnings inside a 10-day hold" needs earnings-date history;
   free data has neither, so they are not approximated.
4. Delisting classification: for a listed name with an open[d+1] but no close
   at d+10, the last close after d+1 in the data; below open[d+1] = collapse
   (the short would have gained), otherwise buyout (the short would have lost).
5. The list-building loop is reproduced from ml_put_horizon.analyse (it is
   inline there, not a function); constants, membership, raw_factor, caches
   and nw_mean_t are imported from it.
6. --limit-weeks N keeps the first N weeks, prints the statistics, writes
   nothing and makes no verdict and no null (the null needs > 42 weeks).

Result (2026-11-10, docs/ml_short_cost.json; 202 weeks 2022-02 ~ 2026-06, 2020 name-weeks)
------------------------------------------------------------------------------------------
PASS, by a thin margin.

    net, f = 5%     mean +0.01672 per 10 sessions, NW t 2.12 (threshold 1.96: the
                    common-shift null's 97.5th pct was 1.22, median -1.14, so the
                    floor binds); 61% of weeks and 72% of 18 quarters positive;
                    halves +0.0239 / +0.0095
    by year         2022 +0.037, 2023 +0.010, 2024 +0.005, 2025 +0.008, 2026 +0.033

Reported only (cannot overturn the verdict):
    gross +0.0219 (t 2.78); f = 0.5% +0.0185 (t 2.34); f = 20% +0.0109 (t 1.38);
    2 x spreads +0.0138 (t 1.74); unhedged +0.0142 (t 1.41); |r| > 200% masked +0.0190
    break-even borrow fee 48% a year; halves 66% / 30%; by year 99% / 30% / 18% / 25% / 90%
    tail: worst 1% of name-weeks sum -21.8 vs total +33.8; 45 name-weeks below -50%,
          11 below -100% (worst SMX week of 2025-11-28, -254%); worst week -29%
          (2026-05-08); max drawdown of the cumulative weekly mean -79 points
    spread tiers (daily $ volume): < $5M +0.5%, $5-20M +0.9%, $20-100M +2.9%,
          >= $100M +2.4%; 'thin trading' (< $2M) +0.9% vs +1.8% for the rest
    no listed name lacked a close at d+10: broad_pit holds only names listed today

Reading: a hedged 10-session short of the list paid on average after costs, but
the margin is gone at a 20% borrow fee or doubled spreads, comes mostly from the
names trading over $20M a day, and the left tail is fat. Per "Decided in
advance": the report's ML bottom-10 section gets one line (mean net at f = 5%,
break-even fee), and the same rule joins ml-avoid-forward before a real short.

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\ml_short_cost.py --limit-weeks 20   # smoke run, no verdict
    .\.venv\Scripts\python.exe scripts\ml_short_cost.py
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

import ml_put_horizon as mph  # noqa: E402  list-building pieces, caches, NW t

logger = logging.getLogger("ml_short_cost")

OUT = REPO / "docs" / "ml_short_cost.json"
IWM_CACHE = mph.RESEARCH / "ml_short_cost_iwm.parquet"
H = 10
NW_LAG = 2
MIN_NAMES = 5
MIN_QUARTER_WEEKS = 5
MIN_QUARTERS = 8
POS_QUARTER_SHARE = 0.60
T_FLOOR = 1.96
BORROW_DAYS = 14 / 360
FEE_PRIMARY, FEE_LOW, FEE_HIGH = 0.05, 0.005, 0.20
IWM_ROUND_TRIP = 0.0002
SEC_FEE = 0.00003
DV_DAYS = 20
SPREAD_TIERS = ((5e6, 0.0060), (20e6, 0.0030), (100e6, 0.0015), (float("inf"), 0.0008))
TIER_NAMES = ("< $5M", "$5-20M", "$20-100M", ">= $100M")
THIN_DOLLAR_VOLUME = 2e6     # us_ml_avoid.THIN_DOLLAR_VOLUME (20-day mean dollar volume)


def spread_cost(dv: np.ndarray) -> np.ndarray:
    out = np.full(len(dv), np.nan)
    lo = 0.0
    for hi, c in SPREAD_TIERS:
        out[(dv >= lo) & (dv < hi)] = c
        lo = hi
    return out


def tier_of(dv: np.ndarray) -> np.ndarray:
    return np.searchsorted([5e6, 20e6, 100e6], dv, side="right")


def iwm_prices(start: str, end: str) -> pd.DataFrame:
    """yfinance auto-adjusted IWM open/close, cached next to the other research caches."""
    if IWM_CACHE.exists():
        df = pd.read_parquet(IWM_CACHE)
        if str(df.index.min().date()) <= start and str(df.index.max().date()) >= end:
            return df
    import yfinance as yf

    raw = yf.download("IWM", start=start, end=(pd.Timestamp(end) + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                      auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "Close"]].rename(columns=str.lower).dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    mph.RESEARCH.mkdir(parents=True, exist_ok=True)
    df.to_parquet(IWM_CACHE)
    logger.info("cached IWM %s..%s (%d days)", df.index.min().date(), df.index.max().date(), len(df))
    return df


def build_weeks():
    """Per list day d: the list (same code path as ml_put_horizon.analyse) and, for every name in any list,
    open[d+1], close[d+10], 20-day median dollar volume and 20-day mean dollar volume at d."""
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    if not mph.PRED_CACHE.exists() or not mph.SPLIT_CACHE.exists():
        raise SystemExit(f"missing {mph.PRED_CACHE.name} / {mph.SPLIT_CACHE.name}: run ml_put_horizon.py --train "
                         "and --fetch-splits first (retraining changes nothing registered, but say so in the output)")
    qlib.init(provider_uri=str(mph.QLIB_DIR), region=REG_US)
    scores = pd.read_parquet(mph.PRED_CACHE)["score"].unstack("instrument")
    scores.index = pd.to_datetime(scores.index)
    split_info = json.loads(mph.SPLIT_CACHE.read_text(encoding="utf-8"))

    start = (scores.index[0] - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    raw = D.features(list(scores.columns), ["$open", "$close", "$volume"], start_time=start)
    o, c, v = (raw[f].unstack("instrument").reindex(columns=scores.columns) for f in ("$open", "$close", "$volume"))
    for f in (o, c, v):
        f.index = pd.to_datetime(f.index)
    raw_close = c * mph.raw_factor(c.index, list(c.columns), split_info["splits"])
    dollar = c * v
    dv_median = dollar.rolling(DV_DAYS, min_periods=DV_DAYS // 2).median()
    dv_mean = dollar.rolling(DV_DAYS, min_periods=DV_DAYS // 2).mean()

    weeks = scores.index.to_series().groupby(scores.index.to_period("W")).max()
    list_days = pd.DatetimeIndex(weeks.values)
    member = mph.membership(list_days).reindex(columns=scores.columns, fill_value=False)
    sp500 = {l.split("\t")[0] for l in (mph.QLIB_DIR / "instruments" / "sp500.txt")
             .read_text(encoding="utf-8").splitlines() if l}
    pos = {d: i for i, d in enumerate(c.index)}

    out, shared_202 = [], 0
    for d in list_days:
        i = pos[d]
        s = scores.loc[d].dropna()
        s = s[[x for x in s.index if member.at[d, x] and x not in sp500]]
        rc = raw_close.loc[d, s.index]
        u = s[rc >= mph.MIN_CLOSE]
        elig = u[rc[u.index] >= mph.LIST_MIN_CLOSE]
        listed = list(elig.nsmallest(mph.LIST_SIZE).index)
        if len(u) < mph.MIN_UNIVERSE or i + H >= len(c.index):
            continue
        shared_202 += i + max(mph.CONTROL, *mph.TESTED) < len(c.index)
        out.append({"d": d, "i": i, "listed": listed})
    logger.info("%d list weeks (%d also in ml_put_horizon's 42-session window)", len(out), shared_202)
    return out, shared_202, o, c, dv_median, dv_mean


def name_week_frame(weeks, o, c, dv_median, dv_mean, iwm) -> pd.DataFrame:
    """One row per (scoring week j, name) for every name that appears in any list: the trade if that name
    were shorted in week j. The real test uses each week's own list; the null re-uses other weeks' lists."""
    names = sorted({x for w in weeks for x in w["listed"]})
    cal = c.index
    rows = []
    for j, w in enumerate(weeks):
        i = w["i"]
        d0, d1 = cal[i + 1], cal[i + H]
        if d0 not in iwm.index or d1 not in iwm.index:
            continue
        r_iwm = float(iwm.at[d1, "close"] / iwm.at[d0, "open"] - 1)
        op = o.iloc[i + 1][names]
        cl = c.iloc[i + H][names]
        r = cl / op - 1
        dvm = dv_median.loc[w["d"], names]
        dva = dv_mean.loc[w["d"], names]
        for x in names:
            rows.append((j, x, op[x], cl[x], r[x], dvm[x], dva[x], r_iwm))
    df = pd.DataFrame(rows, columns=["week", "name", "open1", "close10", "r", "dv_median", "dv_mean", "r_iwm"])
    df["spread"] = spread_cost(df["dv_median"].to_numpy())
    df["gross"] = df["r_iwm"] - df["r"]
    df["fixed"] = df["spread"] + IWM_ROUND_TRIP + 2 * SEC_FEE
    return df


def weekly(df: pd.DataFrame, lists: list[list[str]], value: str) -> pd.Series:
    """Equal-weight mean of `value` over the names of lists[j] that have a return in week j; < MIN_NAMES dropped."""
    key = pd.DataFrame([(j, x) for j, l in enumerate(lists) for x in l], columns=["week", "name"])
    m = key.merge(df[["week", "name", value]].dropna(), on=["week", "name"])
    g = m.groupby("week")[value]
    return g.mean()[g.size() >= MIN_NAMES]


def null_threshold(df: pd.DataFrame, lists: list[list[str]], value: str) -> dict:
    n = len(lists)
    ts = []
    for k in range(mph.K_MIN_WEEKS, n - mph.K_MIN_WEEKS + 1):
        shifted = [lists[(j - k) % n] for j in range(n)]
        x = weekly(df, shifted, value).to_numpy()
        ts.append(mph.nw_mean_t(x, NW_LAG) if len(x) > 10 else np.nan)
    ts = np.array(ts)
    return {"draws": int(np.isfinite(ts).sum()), "weeks": n, "k_min_weeks": mph.K_MIN_WEEKS,
            "q97_5": round(float(np.nanquantile(ts, 0.975)), 2), "median": round(float(np.nanmedian(ts)), 2),
            "max": round(float(np.nanmax(ts)), 2)}


def summary(x: pd.Series, dates: pd.DatetimeIndex) -> dict:
    v = x.to_numpy()
    half = len(v) // 2
    d = dates[x.index]
    q = pd.Series(v, index=d).groupby(d.to_period("Q"))
    qm = q.mean()[q.size() >= MIN_QUARTER_WEEKS]
    return {"weeks": int(len(v)), "mean": round(float(v.mean()), 5), "nw_t": round(mph.nw_mean_t(v, NW_LAG), 2),
            "weeks_positive": round(float((v > 0).mean()), 3),
            "halves": [round(float(v[:half].mean()), 5), round(float(v[half:].mean()), 5)],
            "quarters": int(len(qm)), "quarters_positive": round(float((qm > 0).mean()), 3) if len(qm) else None,
            "by_year": {str(y): round(float(g.mean()), 5) for y, g in pd.Series(v, index=d).groupby(d.year)}}


def breakeven_fee(pre_borrow: pd.Series) -> float:
    """f where mean net = 0: net = pre_borrow - f * 14/360, so f = mean(pre_borrow) * 360/14."""
    return float(pre_borrow.mean() / BORROW_DAYS)


def analyse(limit_weeks: int | None) -> int:
    weeks, shared_202, o, c, dv_median, dv_mean = build_weeks()
    if limit_weeks:
        weeks = weeks[:limit_weeks]
    dates = pd.DatetimeIndex([w["d"] for w in weeks])
    cal = c.index
    iwm = iwm_prices(str(cal[weeks[0]["i"] + 1].date()), str(cal[weeks[-1]["i"] + H].date()))
    df = name_week_frame(weeks, o, c, dv_median, dv_mean, iwm)
    lists = [w["listed"] for w in weeks]

    df["pre_borrow"] = df["gross"] - df["fixed"]
    df["net"] = df["pre_borrow"] - FEE_PRIMARY * BORROW_DAYS
    df["net_f_low"] = df["pre_borrow"] - FEE_LOW * BORROW_DAYS
    df["net_f_high"] = df["pre_borrow"] - FEE_HIGH * BORROW_DAYS
    df["net_2x_spread"] = df["net"] - df["spread"]
    df["unhedged"] = -df["r"] - df["spread"] - SEC_FEE - FEE_PRIMARY * BORROW_DAYS
    df["net_masked"] = df["net"].where(df["r"].abs() <= mph.MAX_ABS_RETURN)

    main = weekly(df, lists, "net")
    res = {"config": {"weeks": len(weeks), "weeks_shared_with_ml_put_horizon": int(min(shared_202, len(weeks))),
                      "weeks_used": int(len(main)), "test_span": [str(dates[0].date()), str(dates[-1].date())],
                      "iwm_cache": str(IWM_CACHE), "limit_weeks": limit_weeks,
                      "retrained": False},
           "net_f5": summary(main, dates)}

    # the real trades only (each week's own list)
    key = pd.DataFrame([(j, x) for j, l in enumerate(lists) for x in l], columns=["week", "name"])
    real = key.merge(df, on=["week", "name"], how="left")
    traded = real.dropna(subset=["r"])
    missing = real[real["r"].isna() & real["open1"].notna()]
    collapse = buyout = 0
    for _, row in missing.iterrows():
        i = weeks[int(row["week"])]["i"]
        after = c[row["name"]].iloc[i + 1:].dropna()
        if len(after):
            collapse += float(after.iloc[-1]) < row["open1"]
            buyout += float(after.iloc[-1]) >= row["open1"]
    res["listed_name_weeks"] = {"listed": int(len(real)), "with_return": int(len(traded)),
                                "no_close_at_d10": int(real["r"].isna().sum()),
                                "of_which_collapse": int(collapse), "of_which_buyout": int(buyout)}

    for col, label in (("gross", "gross"), ("net_f_low", "net_f0.5"), ("net_f_high", "net_f20"),
                       ("net_2x_spread", "net_f5_2x_spread"), ("unhedged", "unhedged_short_f5"),
                       ("net_masked", "net_f5_abs_r_le_200pct")):
        res[label] = summary(weekly(df, lists, col), dates)
    pre = weekly(df, lists, "pre_borrow")
    half = len(pre) // 2
    pd_dates = dates[pre.index]
    res["breakeven_borrow_fee"] = {
        "overall": round(breakeven_fee(pre), 4),
        "halves": [round(breakeven_fee(pre.iloc[:half]), 4), round(breakeven_fee(pre.iloc[half:]), 4)],
        "by_year": {str(y): round(breakeven_fee(g), 4) for y, g in pre.groupby(pd_dates.year)},
    }

    n = traded["net"].sort_values()
    k1, k5 = max(1, int(round(0.01 * len(n)))), max(1, int(round(0.05 * len(n))))
    cum = main.cumsum()
    worst = traded.loc[traded["net"].idxmin()]
    res["tail"] = {
        "worst_name_week": {"name": worst["name"], "week": str(dates[int(worst["week"])].date()),
                            "net": round(float(worst["net"]), 4), "r": round(float(worst["r"]), 4)},
        "sum_net_all_name_weeks": round(float(n.sum()), 3),
        "sum_net_worst_1pct": round(float(n.iloc[:k1].sum()), 3),
        "sum_net_worst_5pct": round(float(n.iloc[:k5].sum()), 3),
        "sum_net_without_worst_1pct": round(float(n.iloc[k1:].sum()), 3),
        "sum_net_without_worst_5pct": round(float(n.iloc[k5:].sum()), 3),
        "worst_week": {"week": str(dates[int(main.idxmin())].date()), "mean_net": round(float(main.min()), 4)},
        "max_drawdown_cum_weekly_mean": round(float((cum - cum.cummax()).min()), 4),
        "name_weeks_net_below_-50pct": int((n < -0.5).sum()),
        "name_weeks_net_below_-100pct": int((n < -1.0).sum()),
        "name_weeks": int(len(n)),
    }
    traded = traded.assign(tier=tier_of(traded["dv_median"].to_numpy()))
    res["by_spread_tier"] = {TIER_NAMES[t]: {"name_weeks": int(len(g)), "mean_net": round(float(g["net"].mean()), 4),
                                             "mean_gross": round(float(g["gross"].mean()), 4)}
                             for t, g in traded.groupby("tier")}
    thin = traded["dv_mean"] < THIN_DOLLAR_VOLUME
    res["squeeze_flags"] = {
        "thin_trading": {"name_weeks": int(thin.sum()), "mean_net": round(float(traded.loc[thin, "net"].mean()), 4)
                         if thin.any() else None,
                         "mean_net_others": round(float(traded.loc[~thin, "net"].mean()), 4)},
        "squeeze_risk": "not computable: needs short-interest history, which free data lacks",
        "earnings_inside_hold": "not computable: needs earnings-date history, which free data lacks",
    }

    if limit_weeks:
        res["verdict"] = "smoke run: no null, no verdict"
    else:
        null = null_threshold(df, lists, "net")
        thr = max(T_FLOOR, null["q97_5"])
        m = res["net_f5"]
        checks = {"mean_positive_and_t": bool(m["mean"] > 0 and m["nw_t"] >= thr),
                  "quarters_share": bool((m["quarters_positive"] or 0) >= POS_QUARTER_SHARE),
                  "halves_positive": bool(all(h > 0 for h in m["halves"])),
                  "enough_quarters": bool(m["quarters"] >= MIN_QUARTERS)}
        res["null"] = null
        res["threshold"] = round(thr, 2)
        res["checks"] = checks
        res["pass"] = bool(all(checks.values()))
        res["verdict"] = ("PASS" if res["pass"] else "FAIL") + (
            "" if res["pass"] else (" (gross > 0)" if res["gross"]["mean"] > 0 else " (gross <= 0)"))

    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    if not limit_weeks:
        OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        logger.info("wrote %s", OUT)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit-weeks", type=int, default=None, help="smoke run on the first N weeks; no verdict")
    args = ap.parse_args()
    return analyse(args.limit_weeks)


if __name__ == "__main__":
    sys.exit(main())
