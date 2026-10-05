r"""Replicating two A-share timing tests on US stocks: market-wide "cold" rebounds and holding-period risk rules.

Why test this
-------------
Second half of the A-share replication batch (the cross-sectional half is scripts/replicate_cross_section.py).
In the A-share repo (Macd-Qlib-Analyzer), both of these failed:

  market_cold_reversal_eval.py (2007~2026): four "market freeze" indicators in their own 5% tail, then the
    equal-weight CSI 300/500/1000 20-day return. All four failed: best C (index 20-day drop) +2.94%,
    t 2.37 vs permutation threshold 2.73, episodes beating the mean 13/24.
  risk_rules_backtest.py (2015~2026): trend-200, 15% trailing stop, volatility sizing x five style groups;
    15 cells all failed. Trend and stop made Sharpe worse in 4 of 5 groups; vol sizing small and positive
    everywhere but under a shared threshold it could hardly pass (a design issue noticed after the fact).

The user asked whether the "anomalies" are A-share-specific. On US data, trend following and volatility
targeting have a long literature (e.g. Faber 2007, Moreira & Muir 2017) -- the expectation is that they do
better here than in A-shares.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above and the A-share ledger.
- This repo: replicate_cross_section.py results (2026-10-04): reversal on broad t 4.65, not on S&P 500;
  overheating fails; S&P 500 losers rebound (reported only).
- Data shape: us_data 2015-01-02 ~ 2026-10-02, broad 3000 / sp500 501 survivors; SPY / QQQ / IWM present.
- No index return conditional on these indicators, and no rule return, has been computed.

Definitions -- part 1, market cold (mirrors market_cold_reversal_eval.py)
------------------------------------------------------------------------
    Market return   equal weight of SPY, QQQ, IWM: close[t+20] / open[t+1] - 1 (primary h = 20).
    Indicators      from the broad universe (survivors -- the bias makes freezes look shallower and rebounds
                    stronger, i.e. towards "it works"):
                      A breadth   share of stocks closing below their own MA20 (higher = colder)
                      B new lows  share closing at their own 60-day low close (higher = colder)
                      C drop      equal-weight SPY/QQQ/IWM 20-day return (lower = colder)
                      D volume    total close x volume, 20-day mean / 250-day mean (lower = colder)
    Trigger         indicator in its coldest 5% of its own previous 750 sessions (>= 500, today excluded).
    Statistic       slope of r20 on the trigger dummy (trigger-day mean minus the rest), Newey-West t, lag 40.
    Threshold       the four trigger series shifted together by k from +/-[250, 1200] within the eligible
                    days, 200 draws, 97.5th percentile of the per-draw max t.
    Halves          before / from 2021-07-01. Episodes: trigger days < 20 sessions apart merge.

Definitions -- part 2, risk rules (mirrors risk_rules_backtest.py)
------------------------------------------------------------------
    Universe        sp500 (501 survivors), split into terciles by 2015 daily-return volatility (the first 252
                    sessions each stock has; before the evaluation period). The A-share test used style groups;
                    this repo has no industry data.
    Rules           R1 hold while close > MA200, else cash.
                    R2 exit when the close is 15% below the highest close since entry; re-enter on a new
                       20-day closing high. Starts invested.
                    R3 position = min(1, own 750-day median of 60-day vol / current 60-day vol).
    Execution       signal at the close of t, trade at the open of t+1; position earns open[t+1] -> open[t+2];
                    cash earns the US 10-year yield / 252 (from the A-share repo's tuning/macro_data/rates.csv.gz
                    when present, else 0); cost 0.05% x position change (US large caps; A-share used 0.15%
                    for stamp duty -- reported gross as well).
    Evaluation      2017-01-01 ~ 2026-09-30 per stock; dSharpe = rule Sharpe - buy-and-hold Sharpe
                    (both excess over cash, annualised). Group = mean over its stocks.
    Threshold       positions shifted circularly by the same k for all stocks (k from +/-[60, 1000]),
                    200 draws, 97.5th percentile of the per-draw max over the 9 cells -- the same design as the
                    A-share test, kept for comparability. Per-rule thresholds are reported, not used.
    Halves          before / from 2021-07-01.

Pre-registered criteria (written 2026-10-04, before any of these returns was computed)
--------------------------------------------------------------------------------------
Part 1, family of 4 (A, B, C, D). Gate: fewer than 8 episodes -> "too few to judge". Holds when:
    1. spread > 0 and NW t >= the permutation threshold
    2. both halves' spreads > 0
    3. >= 60% of episodes have a first-day r20 above the full-period mean r20
Part 2, family of 9 (R1/R2/R3 x three volatility terciles). Holds when:
    1. group mean dSharpe >= the permutation threshold
    2. >= 2/3 of the group's stocks have dSharpe > 0
    3. both halves' group mean dSharpe > 0

Reported, not used to decide
----------------------------
- Part 1: h = 5, 10, 60; mean drawdown during the hold, triggered vs not; per-index spreads; the episode list.
- Part 2: annual-return and max-drawdown differences, mean exposure, gross dSharpe, per-rule thresholds,
  all 501 pooled.
- A side-by-side table with the A-share numbers.

Decided in advance
------------------
- Part 1 any indicator holds -> a market-cold rebound exists in the US where it did not in A-shares (survivorship
  noted). None holds -> as in A-shares, not measurable; the line is closed for US.
- Part 2 a cell holds -> that rule improves risk-adjusted returns for that volatility group in the US, unlike
  A-shares. None holds -> same conclusion as A-shares. No report change without the user either way.

Results (2026-10-04; eligible 2017-12-21 ~ 2026-10-02; 200 draws each)
----------------------------------------------------------------------
The first full run crashed before computing any spread (`(index < date).to_numpy()` on a numpy array);
fixed in place, nothing had been printed or written.

Part 1 (threshold t >= +4.01, null median +0.95; mean r20 +1.17%) -- **none holds, as in A-shares**:
    item       days  episodes  spread   t      halves            beat    dd on/off      | A-share
    A breadth   114     19     +0.94%  +0.75  +0.43% / +1.40%   11/19  -5.3% / -3.1%   | +0.92%, t 0.70
    B new lows  119     21     +0.54%  +0.51  -1.18% / +2.02%   13/20  -5.4% / -3.1%   | +1.73%, t 1.87
    C drop      117     12     +1.70%  +1.00  +3.87% / -1.06%    6/12  -5.4% / -3.1%   | +2.94%, t 2.37
    D volume    133      6     -1.89%  -1.00  too few to judge                         | +2.10%, t 1.00
Same shape as A-shares: small positive spreads, not significant, and deeper drawdowns while holding.

Part 2 (threshold dSharpe >= +0.250, null median +0.003; 165 stocks per tercile) -- **none holds; every
cell is negative**, worse than A-shares:
    pooled 495:  R1 trend-200 -0.165 (19% of stocks better), R2 stop-15% -0.109 (21%), R3 vol sizing -0.049 (22%)
    by tercile:  R1 -0.211 / -0.153 / -0.130   R2 -0.089 / -0.119 / -0.118   R3 -0.036 / -0.060 / -0.051
    (low / mid / high vol); trend and stop cut annual return 2.3~6.0 points for 4~15 points less drawdown.
Per-rule thresholds (reported, not used): R1 +0.250, R2 +0.036, R3 +0.045 -- the A-share design issue
(R3 judged against a threshold set by R1) does not change anything here: R3 is negative.
Caveat that matters here: the universe is survivors, whose buy-and-hold is inflated (they all made it to
2026), and 2017~2026 was a strong US bull market. Both push towards "just hold". Vol sizing turned from a
small positive in A-shares to a small negative here.

Usage
-----
    python scripts/replicate_timing.py --smoke   # trigger and episode counts only, no returns
    python scripts/replicate_timing.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import QLIB_DATA_DIR  # noqa: E402

OUTPUT = REPO / "docs" / "replicate_timing.json"
RATES = Path.home() / "Python" / "Macd-Qlib-Analyzer" / "tuning" / "macro_data" / "rates.csv.gz"
DATA_START = "2015-01-01"
SPLIT = pd.Timestamp("2021-07-01")
SEED = 20261004
DRAWS = 200
SIG = 0.025
INDEXES = ("SPY", "QQQ", "IWM")
# part 1
HORIZONS = (5, 10, 20, 60)
PRIMARY, LAG = 20, 40
TRAIL, TRAIL_MIN, TAIL = 750, 500, 0.05
MIN_STOCKS, EPISODE_GAP, MIN_EPISODES, MIN_SHARE = 300, 20, 8, 0.6
SHIFT_1 = (250, 1200)
ITEMS = {"A_breadth": 1, "B_newlow": 1, "C_drop20": -1, "D_volume": -1}
ASHARE_1 = {"A_breadth": "+0.92%, t 0.70", "B_newlow": "+1.73%, t 1.87", "C_drop20": "+2.94%, t 2.37",
            "D_volume": "+2.10%, t 1.00"}
# part 2
EVAL_FROM, EVAL_TO = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-09-30")
COST = 0.0005
MA_LEN, DD_STOP, REENTRY_HIGH = 200, 0.15, 20
VOL_LEN, VOL_TRAIL, VOL_TRAIL_MIN = 60, 750, 250
SHIFT_2 = (60, 1000)
RULES = ("R1_trend200", "R2_stop15", "R3_voltarget")
TERCILES = ("low_vol", "mid_vol", "high_vol")
ASHARE_2 = "A-share 15 cells all failed (threshold 0.312); R1/R2 negative in 4 of 5 groups, R3 +0.04 ~ +0.07"


# ---------------------------------------------------------------- data

def load(universe_or_list, fields=("$open", "$close", "$volume")):
    from qlib.data import D

    inst = D.instruments(universe_or_list) if isinstance(universe_or_list, str) else list(universe_or_list)
    f = D.features(inst, list(fields), start_time=DATA_START)
    f.columns = [c.strip("$") for c in fields]
    return {c: f[c].unstack(level=0).sort_index() for c in f.columns}


def cash_series(index: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    if RATES.is_file():
        # The file's akshare column names ("date", "US Treasury 10y yield"), escaped to keep this file ASCII.
        date_col, y10_col = "\u65e5\u671f", "\u7f8e\u56fd\u56fd\u503a\u6536\u76ca\u738710\u5e74"
        r = pd.read_csv(RATES, parse_dates=[date_col]).set_index(date_col)[y10_col].dropna()
        s = (r.reindex(index.union(r.index)).ffill().reindex(index) / 100 / 252).fillna(0.0)
        return s, "US 10-year yield (A-share repo rates.csv.gz)"
    return pd.Series(0.0, index=index), "zero (rates file not found)"


# ---------------------------------------------------------------- part 1

def nw_slope(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[float, float]:
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    xu = X * u[:, None]
    s = xu.T @ xu
    for i in range(1, min(lag, len(y) - 1) + 1):
        g = xu[i:].T @ xu[:-i]
        s += (1 - i / (lag + 1)) * (g + g.T)
    inv = np.linalg.inv(X.T @ X)
    var = (inv @ s @ inv)[1, 1]
    se = math.sqrt(var) if var > 0 else float("nan")
    return float(beta[1]), (float(beta[1] / se) if se == se and se > 0 else float("nan"))


def trailing_pct(x: pd.Series) -> pd.Series:
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        past = v[max(0, t - TRAIL):t]
        past = past[np.isfinite(past)]
        if len(past) >= TRAIL_MIN and np.isfinite(v[t]):
            out[t] = (past < v[t]).mean()
    return pd.Series(out, index=x.index)


def episodes(flag: np.ndarray) -> list[list[int]]:
    groups: list[list[int]] = []
    for p in np.flatnonzero(flag):
        if groups and p - groups[-1][-1] < EPISODE_GAP:
            groups[-1].append(int(p))
        else:
            groups.append([int(p)])
    return groups


def part1_frame():
    stocks = load("broad")
    idx = load(INDEXES, ("$open", "$close"))
    close, volume = stocks["close"], stocks["volume"].reindex(stocks["close"].index)
    days = close.index
    ic, io = idx["close"].reindex(days), idx["open"].reindex(days)
    ma20 = close.rolling(20, min_periods=20).mean()
    low60 = close.rolling(60, min_periods=60).min()
    f = pd.DataFrame(index=days)
    f["n_stocks"] = close.notna().sum(axis=1)
    f["A_breadth"] = ((close < ma20) & ma20.notna()).sum(axis=1) / ma20.notna().sum(axis=1)
    f["B_newlow"] = ((close <= low60) & low60.notna()).sum(axis=1) / low60.notna().sum(axis=1)
    f["C_drop20"] = (ic / ic.shift(20) - 1).mean(axis=1, skipna=False)
    dollar = (close * volume).sum(axis=1, min_count=1)
    f["D_volume"] = dollar.rolling(20, min_periods=20).mean() / dollar.rolling(250, min_periods=250).mean()
    entry = io.shift(-1)
    for h in HORIZONS:
        f[f"r{h}"] = (ic.shift(-h) / entry - 1).mean(axis=1, skipna=False)
        lows = ic.iloc[::-1].rolling(h, min_periods=h).min().iloc[::-1].shift(-1)
        f[f"dd{h}"] = (lows / entry - 1).mean(axis=1, skipna=False)
        for sym in INDEXES:
            f[f"r{h}_{sym}"] = ic[sym].shift(-h) / entry[sym] - 1
    pct = {k: trailing_pct(f[k]) for k in ITEMS}
    f["eligible"] = (f["n_stocks"] >= MIN_STOCKS) & pd.concat(pct, axis=1).notna().all(axis=1)
    flags = {}
    for k, d in ITEMS.items():
        cold = pct[k] >= 1 - TAIL if d > 0 else pct[k] <= TAIL
        flags[k] = (cold & f["eligible"]).fillna(False).to_numpy(bool)
    return f, flags


def spread(f: pd.DataFrame, flag: np.ndarray, col: str, mask=None) -> dict:
    keep = f["eligible"].to_numpy() & f[col].notna().to_numpy()
    if mask is not None:
        keep &= mask
    x = flag[keep].astype(float)
    if x.sum() == 0:
        return {"spread": float("nan"), "t": float("nan"), "days": 0}
    b, t = nw_slope(f[col].to_numpy(float)[keep], x, LAG)
    return {"spread": b, "t": t, "days": int(x.sum())}


def part1(f, flags, rng) -> dict:
    base = float(f.loc[f["eligible"], f"r{PRIMARY}"].mean())
    first = np.asarray(f.index < SPLIT)
    res = {}
    r = f[f"r{PRIMARY}"].to_numpy()
    for k, flag in flags.items():
        s = spread(f, flag, f"r{PRIMARY}")
        eps = episodes(flag)
        firsts = [float(r[g[0]]) for g in eps if np.isfinite(r[g[0]])]
        res[k] = {**s, "first_half": spread(f, flag, f"r{PRIMARY}", first)["spread"],
                  "second_half": spread(f, flag, f"r{PRIMARY}", ~first)["spread"],
                  "episodes": len(eps), "episodes_beat": int(sum(v > base for v in firsts)),
                  "episodes_scored": len(firsts),
                  "episode_list": [[str(f.index[g[0]].date()), str(f.index[g[-1]].date()), len(g),
                                    float(r[g[0]])] for g in eps],
                  "other_h": {h: spread(f, flag, f"r{h}") for h in HORIZONS if h != PRIMARY},
                  "per_index": {sym: spread(f, flag, f"r{PRIMARY}_{sym}") for sym in INDEXES},
                  "dd_on": float(np.nanmean(f[f"dd{PRIMARY}"].to_numpy()[flag])),
                  "dd_off": float(f.loc[f["eligible"].to_numpy() & ~flag, f"dd{PRIMARY}"].mean())}
    pos = np.flatnonzero(f["eligible"].to_numpy())
    null = []
    for _ in range(DRAWS):
        k = int(rng.integers(*SHIFT_1)) * (1 if rng.random() < 0.5 else -1)
        best = -np.inf
        for flag in flags.values():
            sh = np.zeros(len(f), bool)
            sh[pos] = np.roll(flag[pos], k)
            t = spread(f, sh, f"r{PRIMARY}")["t"]
            if t == t:
                best = max(best, t)
        null.append(best)
    finite = [x for x in null if np.isfinite(x)]
    thr = float(np.quantile(finite, 1 - SIG))
    for e in res.values():
        if e["episodes"] < MIN_EPISODES:
            e["verdict"] = "too few to judge"
        else:
            ok = (e["spread"] > 0 and e["t"] >= thr and e["first_half"] > 0 and e["second_half"] > 0
                  and e["episodes_scored"] and e["episodes_beat"] / e["episodes_scored"] >= MIN_SHARE)
            e["verdict"] = "holds" if ok else "fails"
    return {"threshold": thr, "null_median": float(np.median(finite)), "base_r20": base,
            "eligible_days": int(f["eligible"].sum()), "items": res}


# ---------------------------------------------------------------- part 2

def positions(c: pd.Series) -> dict[str, pd.Series]:
    ma = c.rolling(MA_LEN, min_periods=MA_LEN).mean()
    r1 = (c > ma).astype(float).where(ma.notna())
    v = c.to_numpy()
    hi20 = c.shift(1).rolling(REENTRY_HIGH, min_periods=REENTRY_HIGH).max().to_numpy()
    r2 = np.full(len(v), np.nan)
    holding, peak = True, np.nan
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            r2[i] = r2[i - 1] if i else np.nan
            continue
        if holding:
            peak = v[i] if not np.isfinite(peak) else max(peak, v[i])
            if v[i] < peak * (1 - DD_STOP):
                holding = False
        elif np.isfinite(hi20[i]) and v[i] >= hi20[i]:
            holding, peak = True, v[i]
        r2[i] = 1.0 if holding else 0.0
    r2 = pd.Series(r2, index=c.index).where(ma.notna())
    vol = c.pct_change().rolling(VOL_LEN, min_periods=VOL_LEN).std() * np.sqrt(252)
    target = vol.rolling(VOL_TRAIL, min_periods=VOL_TRAIL_MIN).median().shift(1)
    r3 = (target / vol).clip(upper=1.0)
    return {"R1_trend200": r1, "R2_stop15": r2, "R3_voltarget": r3}


def metrics(x: np.ndarray, c: np.ndarray) -> dict:
    ok = np.isfinite(x)
    x, c = x[ok], c[ok]
    if len(x) < 250:
        return {}
    nav = np.cumprod(1 + x)
    ex = x - c
    return {"ann": float(nav[-1] ** (252 / len(x)) - 1),
            "sharpe": float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else float("nan"),
            "max_dd": float((nav / np.maximum.accumulate(nav) - 1).min())}


def stock_frames(px, cash) -> tuple[dict, dict]:
    frames, tercile_of = {}, {}
    close, opn = px["close"], px["open"]
    vol0 = {}
    for s in close.columns:
        c = close[s].dropna()
        if len(c) < 600:
            continue
        vol0[s] = float(c.pct_change().iloc[1:253].std() * np.sqrt(252))
        pos = positions(close[s])
        o = opn[s]
        r_next = (o.shift(-1) / o - 1).shift(-1)
        fr = pd.DataFrame({"r": r_next, "cash": cash, **pos})
        fr = fr[(fr.index >= EVAL_FROM) & (fr.index <= EVAL_TO)]
        fr = fr[fr[list(RULES)].notna().all(axis=1) & fr["r"].notna()]
        if len(fr) >= 500:
            frames[s] = fr
    v = pd.Series({s: vol0[s] for s in frames})
    cuts = v.quantile([1 / 3, 2 / 3]).to_numpy()
    for s, x in v.items():
        tercile_of[s] = TERCILES[0] if x <= cuts[0] else (TERCILES[1] if x <= cuts[1] else TERCILES[2])
    return frames, tercile_of


def eval_stock(fr: pd.DataFrame, rule: str, shift: int = 0, mask=None, cost: float = COST) -> dict | None:
    f = fr if mask is None else fr[mask(fr.index)]
    if len(f) < 250:
        return None
    pos = f[rule].to_numpy()
    if shift:
        pos = np.roll(pos, shift)
    r, c = f["r"].to_numpy(), f["cash"].to_numpy()
    trade = np.abs(np.diff(pos, prepend=pos[0]))
    m_rule, m_bh = metrics(pos * r + (1 - pos) * c - trade * cost, c), metrics(r, c)
    if not m_rule or not m_bh:
        return None
    return {"d_sharpe": m_rule["sharpe"] - m_bh["sharpe"], "d_ann": m_rule["ann"] - m_bh["ann"],
            "d_dd": m_rule["max_dd"] - m_bh["max_dd"], "exposure": float(pos.mean())}


def cell(frames, members, rule, shift=0, mask=None, cost=COST) -> dict:
    vals = [v for v in (eval_stock(frames[s], rule, shift, mask, cost) for s in members) if v]
    if not vals:
        return {"n": 0, "d_sharpe": float("nan")}
    ds = np.array([v["d_sharpe"] for v in vals])
    return {"n": len(vals), "d_sharpe": float(ds.mean()), "share_pos": float((ds > 0).mean()),
            "d_ann": float(np.mean([v["d_ann"] for v in vals])), "d_dd": float(np.mean([v["d_dd"] for v in vals])),
            "exposure": float(np.mean([v["exposure"] for v in vals]))}


def part2(px, cash, rng) -> dict:
    frames, tercile_of = stock_frames(px, cash)
    groups = {t: [s for s, g in tercile_of.items() if g == t] for t in TERCILES}
    obs = {}
    for t, mem in groups.items():
        for r in RULES:
            e = cell(frames, mem, r)
            e["first"] = cell(frames, mem, r, mask=lambda i: i < SPLIT)["d_sharpe"]
            e["second"] = cell(frames, mem, r, mask=lambda i: i >= SPLIT)["d_sharpe"]
            e["gross_d_sharpe"] = cell(frames, mem, r, cost=0.0)["d_sharpe"]
            obs[f"{r}|{t}"] = e
    null, per_rule = [], {r: [] for r in RULES}
    for _ in range(DRAWS):
        k = int(rng.integers(*SHIFT_2)) * (1 if rng.random() < 0.5 else -1)
        vals = {(r, t): cell(frames, mem, r, shift=k)["d_sharpe"] for t, mem in groups.items() for r in RULES}
        null.append(max(vals.values()))
        for r in RULES:
            per_rule[r].append(max(v for (rr, _), v in vals.items() if rr == r))
    thr = float(np.quantile(null, 1 - SIG))
    for e in obs.values():
        e["verdict"] = "holds" if (e["d_sharpe"] >= thr and e["share_pos"] >= 2 / 3
                                   and e["first"] > 0 and e["second"] > 0) else "fails"
    pooled = {r: cell(frames, list(frames), r) for r in RULES}
    return {"threshold": thr, "null_median": float(np.median(null)),
            "per_rule_threshold": {r: float(np.quantile(v, 1 - SIG)) for r, v in per_rule.items()},
            "stocks": len(frames), "group_sizes": {t: len(m) for t, m in groups.items()},
            "cells": obs, "pooled": pooled}


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    t0 = time.time()
    f, flags = part1_frame()
    px = load("sp500", ("$open", "$close"))
    cash, cash_src = cash_series(px["close"].index)
    print(f"loaded in {time.time() - t0:.0f}s; eligible days {int(f['eligible'].sum())} "
          f"({f.index[f['eligible']].min().date()} ~ {f.index[f['eligible']].max().date()}); cash: {cash_src}", flush=True)
    if args.smoke:
        for k, flag in flags.items():
            print(f"  {k}: {int(flag.sum())} trigger days, {len(episodes(flag))} episodes")
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    rng = np.random.default_rng(SEED)
    p1 = part1(f, flags, rng)
    p2 = part2(px, cash, rng)
    OUTPUT.write_text(json.dumps({"cash": cash_src, "part1": p1, "part2": p2}, indent=1, default=str),
                      encoding="utf-8")

    print(f"\n[part 1: market cold] threshold t >= {p1['threshold']:+.2f} (null median {p1['null_median']:+.2f}); "
          f"mean r20 {p1['base_r20']:+.2%}")
    for k, e in p1["items"].items():
        print(f"  {k:10s} days {e['days']:4d} episodes {e['episodes']:3d}  spread {e['spread']:+.2%}  t {e['t']:+.2f}  "
              f"halves {e['first_half']:+.2%} / {e['second_half']:+.2%}  beat {e['episodes_beat']}/{e['episodes_scored']}  "
              f"dd {e['dd_on']:+.1%} / {e['dd_off']:+.1%}  {e['verdict']}  | A-share {ASHARE_1[k]}")
    print(f"\n[part 2: risk rules] threshold dSharpe >= {p2['threshold']:+.3f} (null median {p2['null_median']:+.3f}); "
          f"per-rule (reported) {', '.join(f'{r} {v:+.3f}' for r, v in p2['per_rule_threshold'].items())}; "
          f"groups {p2['group_sizes']}")
    for k, e in p2["cells"].items():
        print(f"  {k:24s} dSharpe {e['d_sharpe']:+.3f} (gross {e['gross_d_sharpe']:+.3f})  pos {e['share_pos']:.0%}  "
              f"halves {e['first']:+.3f} / {e['second']:+.3f}  dAnn {e['d_ann']:+.2%}  dDD {e['d_dd']:+.1%}  "
              f"exposure {e['exposure']:.0%}  {e['verdict']}")
    print("  pooled: " + "; ".join(f"{r} {v['d_sharpe']:+.3f} ({v['share_pos']:.0%} pos)" for r, v in p2["pooled"].items()))
    print(f"  {ASHARE_2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
