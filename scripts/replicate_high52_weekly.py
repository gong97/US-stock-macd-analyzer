r"""Replicating two A-share results on US stocks: after a close at a new 52-week high, and after a weekly double-bottom
breakout, does the stock underperform here too?

Why test this
-------------
2026-11-23 in the A-share repo (Macd-Qlib-Analyzer) a method audit found that three long-lookback tests had used the
common-shift range |k| in [130, 600) that was written for short patterns. That range falls inside the formation
period (lookback + hold), which inflates the null (docs/research-workflow.md section 4 already required min shift >
lookback + hold). The re-run (scripts/permutation_shift_recheck.py there; only the shift range changed, the original
range first reproduced the original thresholds) flipped two ledger entries to "holds (underperforms)":
- high52-breakout (scripts/high52_eval.py): close above the highest close of the prior 250 sessions, fresh, 20-session
  cooldown, buy next open, holding windows that contain a February session dropped (the cited study's condition).
                          S2 2007~2016                     S1 2017~2026
    B1 H20 (no Feb)       -0.0404 t -4.12 (thr 2.90)       -0.0538 t -4.16 (thr 2.61)
    B2 H60 (no Feb)       -0.0431 t -3.35                  -0.0570 t -3.47
  (thresholds before the correction 4.68 / 6.96). Reported only there: dropping events in that day's top 10% by
  5-day return leaves t -0.47 / -0.44 (H60 about 0); residual after 5/20/60-day returns S2 +2.49, S1 +1.36 -- the lag
  is almost all the run-up before the breakout (short-term reversal). Top third by turnover worse (t -5.46 / -4.11).
- weekly-double-top-bottom (scripts/weekly_double_top_bottom_eval.py): weekly double bottom, weekly close 2% above the
  neckline, buy next open.
    B2 H60                -0.0724 t -3.13 (thr 2.96)       -0.0629 t -4.32 (thr 2.55)    -> holds (underperforms)
    B1 H20                -0.0718 t -2.88                  -0.0602 t -3.89               -> S2 misses by 0.08
    T1 / T2 weekly double top break: no direction (|t| <= 1.78)
  (thresholds before the correction 5.69 / 5.21.)
Both A-share scripts say: replicate on US stocks if an item holds. The user asked for it 2026-11-23.
ledger check here: no new-high or weekly-pattern return test. sr-levels-us looked at 52-week highs only as a
resistance LEVEL (reversal after a touch, +1.7 points vs random, not significant) -- not the return after a breakout.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above.
- This repo: head-and-shoulders bottoms and the user W bottom replicate (underperform), only in small / mid caps (no
  direction in the top third by dollar volume); triangles and the platform retest do not replicate; short-term
  reversal on broad is about a third of the A-share size and absent on the S&P 500 (reversal-us-broad). US 12-1
  momentum is the textbook direction in the literature (not tested here).
- No US return after a 52-week high or after a weekly double bottom was computed before this was committed. Event
  counts (--count-only) below.

Definitions (the A-share ones unchanged; differences marked *)
----------------------------------------------------------------
All on adjusted prices; a session is valid if close and open are present and volume > 0.
    Universe  * broad_pit point-in-time members (monthly top 3000 by dollar volume, price >= $5; survivors only).
    Data      * qlib us_data from 2015-01-02, loaded by symbol list so a stock's history before it joined broad_pit
                is there (the 250-session lookback needs it); membership from the broad_pit spans.
    Event day * must be a broad_pit member day. Signals 2016-01-01 until 60 sessions remain.
    NH  new 52-week high (high52_eval.breakout_flags): close > max close of the prior 250 rows (calendar rows, >= 200
        present), the close 250 rows earlier present, not true the row before (fresh); next event for the stock
        only > 20 rows later.
        Holding windows (sessions s+1 .. s+H) that contain a February session are dropped (day-level, as in A-shares).
    WB  weekly double bottom (weekly_double_top_bottom_eval.events_week, bottoms): weekly bars from each stock's
        valid sessions, W-FRI weeks; pivot = weekly close is the strict max / min of +-2 weeks (window not flat);
        alternating stack; on a low pushed or replacing the top, the top three are P1 (low), T (high), P2 (low):
        min / max of the two lows >= 0.97; max(P1, P2) <= T x 0.90; P1 to P2 8 ~ 52 weeks; P1 >= 12 weeks in and
        the highest weekly close of the 12 weeks before P1 > T. Event: from P2 + 2 weeks to P2 + 12 weeks, the
        first weekly close > T x 1.02; a weekly close below min(P1, P2) first cancels it. 12-week cooldown; the
        close 60 rows earlier must exist. The event is the week's last session.
    Return    * close[s+H] / open[s+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic   percentile of the return among broad_pit members that day, minus 0.5; mean over the day's events ->
                quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; the A-share tests used two separate samples).
    Threshold   NH and WB flags shifted by one common k for all stocks (circular over the signal period),
              * |k| in [420, 1200) sessions (the corrected A-share range for the weekly test, which also clears the
                52-week test's 250 + 60), 200 draws; 97.5th percentile of the per-draw max |t| over the three
                items, floored at 1.96. February masks stay with the calendar.

Pre-registered rules (written 2026-11-23, before any US return after these events was computed)
--------------------------------------------------------------------------------------------------
Family of 3, two-sided (the A-share items that hold):
    H1  new 52-week high, H = 20, no Feb      H2  new 52-week high, H = 60, no Feb      W2  weekly double bottom, H = 60
An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of t
    3. both halves' means have the sign of t
    4. >= 8 valid quarters; fewer -> too few to judge
An item "replicates" = it has a direction AND it is negative (the A-share direction for all three).
Read separately: new 52-week high (H1 or H2), weekly double bottom (W2).

Reported only
-------------
- Residual (daily cross-sectional OLS over members on the past 5/20/60-day return percentiles and squares).
- Top third by 20-day mean dollar volume among members that day; S&P 500 members (today's list -- not point-in-time).
- NH: February windows kept; events outside that day's top 10% by 5-day return (A-share listed item).
- WB: H = 20 (the A-share B1, which missed).

Decided in advance
------------------
- New 52-week high replicates -> "a fresh 52-week high is not a buy point" holds in both markets. The user chose
  2026-11-23 to tag A-share "new 52-week / all-time high" reasons in DSA; the US rule would get the same tag (wording
  checked with the user before the change). No US ML follow-up (the US ML list is a small/mid-cap avoid list).
- Weekly double bottom replicates -> same reading as the US W bottom; DSA US wording for double bottoms is the
  user's call (it is still under the generic "patterns have no direction" tag).
- A direction but positive -> the US goes the textbook way, opposite to A-shares; ledger entry; any use is the user's
  call plus a forward review. Does not reopen the A-share lines.
- No direction -> the A-share result is A-share-specific; nothing changes in either repo.

Implementation check (no qlib)
------------------------------
--selftest: hand-built cases (a 52-week breakout with its cooldown; a weekly double bottom breaking out in week 35),
plus parity with the A-share functions on random data when the A-share repo sits next to this one:
high52_eval.prepare + breakout_flags on random panels with gaps, weekly_double_top_bottom_eval.weekly and
events_week (bottoms).

Smoke (--count-only, after registering bfd497a; no returns read; parameters unchanged by it)
--------------------------------------------------------------------------------------------
broad_pit 4,437 symbols loaded with full history from 2015-01-02; signal days 2016-01-04 ~ 2026-08-12 (2,667);
99.3% of member-days have the close 250 rows back.
    NH new 52-week high   65,203 events (3,790 symbols), 43/43 quarters with >= 5 event days, S&P 500 (today's) 14,903
                          without February windows: H20 53,093 (43/43), H60 42,265 (43/43)
                          per year 2,478 (2022) ~ 9,276 (2021)       (A-shares: S2 30,288, S1 43,681)
    WB weekly double bottom  935 events (806 symbols), 41/43 quarters, S&P 500 (today's) 136
                          per year 46 (2016) ~ 127 (2019)              (A-shares: S2 691, S1 1,979)
WB is sparse (about 22 events a quarter), so its power is well below the A-share test's; all items have >= 8 quarters.

Result (2026-11-23; registered bfd497a, smoke 22b6cdd; 200 common-shift draws; threshold |t| >= 5.03, null median 2.91)
---------------------------------------------------------------------------------------------------------------------
**Neither replicates: by the registered rule both A-share results are A-share-specific.**
    H1 new high H20 (no Feb)   -0.0041  t -0.69  61% of 43 quarters  halves -0.0125 / +0.0047   no direction  (A: -4.12 / -4.16)
    H2 new high H60 (no Feb)   +0.0027  t +0.35  56% of 43           halves +0.0028 / +0.0025   no direction  (A: -3.35 / -3.47)
    W2 weekly dbl bottom H60   -0.0433  t -2.88  68% of 41           halves -0.0514 / -0.0356   no direction  (A: -3.13 / -4.32)
The null is wide (median 2.91). Probable reason (not checked): new-high flags shifted by a year or more still mark
trending names, and US stocks trend (12-1 momentum), so the shifted sets carry real return spread. That costs power, but it does not matter for the
new high: H1 / H2 are about 0 under any bar. The weekly double bottom leans the A-share way with a similar size
(A-shares -0.063 ~ -0.072) on only 935 events; it fails the registered bar, so it is not a result.
Reported only (cannot overturn the above):
- New high, residual after 5/20/60-day returns: +0.0069 (t +1.82) / +0.0126 (t +2.31) -- once the run-up is netted
  out, a new US 52-week high leans positive (the textbook / George-Hwang direction), the opposite of A-shares.
  February windows kept: t -0.60 / +0.67. Without that day's top 10% by 5-day return: t +0.43 / +0.94.
  Top third by dollar volume: t +0.20 / +0.61. S&P 500 (today's list): +0.0153 (t +1.84) / +0.0283 (t +2.37),
  survivorship-exposed.
- Weekly double bottom: residual -0.0243 (t -1.73); H20 -0.0307 (t -1.90); top third by dollar volume +0.0551
  (t +1.85, 19 quarters) -- like the H&S and W bottoms here, any lag is in small / mid caps; S&P 500 only 5 quarters.
Handling (decided in advance): no direction -> A-share-specific; nothing changes in either repo. DSA's US rule does
not tag new highs (the generic "breakout" tag still applies to "breakout" wording) and keeps double bottoms under
"patterns have no direction".

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_high52_weekly.py --selftest
    .venv/Scripts/python scripts/replicate_high52_weekly.py --count-only
    .venv/Scripts/python scripts/replicate_high52_weekly.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from replicate_platform_retest import has_direction, stat  # noqa: E402
from skill_eval import MAX_ABS_RETURN, QLIB_DATA_DIR  # noqa: E402

logger = logging.getLogger("replicate_high52_weekly")

OUTPUT = REPO / "docs" / "replicate_high52_weekly.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
HOLDS = (20, 60)
# new 52-week high (high52_eval)
LOOK, LOOK_MIN, NH_COOLDOWN = 250, 200, 20
# weekly double bottom (weekly_double_top_bottom_eval)
WK, TOL, RETRACE = 2, 0.03, 0.10
SPAN_MIN, SPAN_MAX, PRIOR = 8, 52, 12
BRK, LOOKAHEAD, WB_COOLDOWN = 0.02, 12, 12
HIST = 60
MIN_SHIFT, MAX_SHIFT, DRAWS = 420, 1200, 200
MIN_THRESHOLD = 1.96
SEED = 20261123
ITEMS = {"H1": ("NH", 20), "H2": ("NH", 60), "W2": ("WB", 60)}
FEB_ITEMS = ("NH",)
FLAGS = ("NH", "WB")
A_SHARE_SCRIPTS = REPO.parent / "Macd-Qlib-Analyzer" / "scripts"


# ---------------------------------------------------------------- data

def load() -> dict:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    spans = D.list_instruments(D.instruments("broad_pit"), start_time=DATA_START, as_list=False)
    syms = sorted(spans)
    frame = D.features(syms, ["$open", "$high", "$low", "$close", "$volume"], start_time=DATA_START)
    frame.columns = ["open", "high", "low", "close", "volume"]
    w = {f: frame[f].unstack(level=0).sort_index().astype("float64") for f in frame.columns}
    dates, cols = w["close"].index, w["close"].columns
    member = np.zeros(w["close"].shape, dtype=bool)
    cidx = {c: j for j, c in enumerate(cols)}
    for sym, ranges in spans.items():
        if sym not in cidx:
            continue
        for a, b in ranges:
            member[(dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)), cidx[sym]] = True
    valid = (w["close"].notna() & w["open"].notna() & (w["volume"] > 0)).to_numpy()
    for f in ("open", "high", "low", "close"):
        w[f] = w[f].where(valid)
    w["member"] = pd.DataFrame(member & valid, index=dates, columns=cols)
    sp = D.list_instruments(D.instruments("sp500"), as_list=True)
    w["sp500"] = cols.isin(sp)
    logger.info("loaded %d broad_pit symbols (full history), %s ~ %s", len(cols), dates[0].date(), dates[-1].date())
    return w


# ---------------------------------------------------------------- new 52-week high (mirror of high52_eval)

def nh_flags(c: pd.DataFrame) -> np.ndarray:
    hiprev = c.shift(1).rolling(LOOK, min_periods=LOOK_MIN).max()
    has_year = c.shift(LOOK).notna()
    brk = (c > hiprev) & has_year
    fresh = (brk & ~brk.shift(1, fill_value=False)).to_numpy()
    out = np.zeros_like(fresh)
    for j in range(fresh.shape[1]):
        last = -10 ** 9
        for t in np.flatnonzero(fresh[:, j]):
            if t - last > NH_COOLDOWN:
                out[t, j], last = True, t
    return out


def feb_window(days: pd.DatetimeIndex, H: int) -> np.ndarray:
    """True where sessions t+1 .. t+H contain a February session (or the window runs past the data)."""
    feb = (days.month == 2).astype(int)
    c = np.r_[0, np.cumsum(feb)]
    n = len(days)
    out = np.ones(n, dtype=bool)
    for t in range(n - H):
        out[t] = c[t + H + 1] - c[t + 1] > 0
    return out


# ---------------------------------------------------------------- weekly double bottom (mirror of the A-share code)

def pivots(x: np.ndarray, k: int = WK) -> list[tuple[int, int]]:
    if len(x) < 2 * k + 1:
        return []
    win = sliding_window_view(x, 2 * k + 1)
    flat = win.max(axis=1) == win.min(axis=1)
    hi = np.flatnonzero((win.argmax(axis=1) == k) & ~flat) + k
    lo = np.flatnonzero((win.argmin(axis=1) == k) & ~flat) + k
    return sorted([(int(i), 1) for i in hi] + [(int(i), -1) for i in lo])


def weekly(week: np.ndarray, c: np.ndarray, h: np.ndarray, lo: np.ndarray):
    """Daily (valid sessions only) -> weekly: close, high, low, index of each week's last session in the input."""
    if len(c) == 0:
        return c, h, lo, np.zeros(0, dtype=np.int64)
    cut = np.flatnonzero(np.diff(week)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut - 1, len(c) - 1]
    return c[ends], np.fmax.reduceat(h, starts), np.fmin.reduceat(lo, starts), ends


def bottoms_week(x: np.ndarray) -> list[int]:
    """Weekly double-bottom breakout weeks on one stock's weekly closes, before the cooldown."""
    n = len(x)
    out: list[int] = []
    stack: list[tuple[int, int, float]] = []
    for i, t in pivots(x):
        v = x[i]
        if stack and stack[-1][1] == t:
            if (v > stack[-1][2]) if t == 1 else (v < stack[-1][2]):
                stack[-1] = (i, t, v)
            else:
                continue
        else:
            stack.append((i, t, v))
        if t != -1 or len(stack) < 3:
            continue
        (a, _, P1), (_, _, T), (e, _, P2) = stack[-3:]
        if not (SPAN_MIN <= e - a <= SPAN_MAX and a >= PRIOR):
            continue
        lo, hi = min(P1, P2), max(P1, P2)
        if lo / hi < 1 - TOL or hi > T * (1 - RETRACE) or not x[a - PRIOR:a].max() > T:
            continue
        s0 = e + WK
        if s0 >= n:
            continue
        for s in range(e + 1, min(e + LOOKAHEAD + 1, n)):
            if x[s] < lo:
                break
            if s >= s0 and x[s] > T * (1 + BRK):
                out.append(s)
                break
    return out


def wb_flags(w: dict) -> np.ndarray:
    c = w["close"]
    cn, hn, ln = c.to_numpy(), w["high"].to_numpy(), w["low"].to_numpy()
    week = c.index.to_period("W-FRI").asi8
    listed = c.shift(HIST).notna().to_numpy()
    out = np.zeros(cn.shape, dtype=bool)
    for j in range(cn.shape[1]):
        pos = np.flatnonzero(np.isfinite(cn[:, j]))
        if len(pos) == 0:
            continue
        x, _, _, ends = weekly(week[pos], cn[pos, j], hn[pos, j], ln[pos, j])
        rows = pos[ends]
        last = -10 ** 9
        for i in sorted(bottoms_week(x)):
            if i - last >= WB_COOLDOWN and listed[rows[i], j]:
                out[rows[i], j] = True
                last = i
    return out


def events(w: dict) -> dict[str, np.ndarray]:
    m = w["member"].to_numpy()
    return {"NH": nh_flags(w["close"]) & m, "WB": wb_flags(w) & m}


# ---------------------------------------------------------------- returns, statistic, null

def percentiles(w: dict, holds=HOLDS) -> tuple[dict, dict]:
    """Holding-return percentile among members (minus 0.5) and its residual on past 5/20/60-day returns."""
    c, o, member = w["close"], w["open"], w["member"]
    ranks = {p: ((c / c.shift(p) - 1).where(member).rank(axis=1, pct=True) - 0.5).to_numpy() for p in (5, 20, 60)}
    pct, res = {}, {}
    for H in holds:
        r = c.shift(-H) / o.shift(-1) - 1
        r = r.where(r.abs() <= MAX_ABS_RETURN).where(member)
        p = (r.rank(axis=1, pct=True) - 0.5).to_numpy()
        pct[H] = p
        out = np.full(p.shape, np.nan)
        for i in range(p.shape[0]):
            y = p[i]
            cols = [np.ones_like(y)]
            for k in (5, 20, 60):
                cols += [ranks[k][i], ranks[k][i] ** 2]
            X = np.column_stack(cols)
            ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
            if ok.sum() < X.shape[1] + 30:
                continue
            beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
            out[i, ok] = y[ok] - X[ok] @ beta
        res[H] = out
    return pct, res


def item_flags(f: str, H: int, flags: np.ndarray, keep: dict) -> np.ndarray:
    return flags & keep[H][:, None] if f in FEB_ITEMS else flags


def permutation(days, ev, pct, keep, rng) -> dict:
    ks = rng.choice(np.r_[np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)], size=DRAWS, replace=False)
    fam = []
    for k in ks:
        rolled = {f: np.roll(ev[f], int(k), axis=0) for f in FLAGS}
        fam.append(max(abs(stat(days, item_flags(f, H, rolled[f], keep), pct[H])["t"]) for f, H in ITEMS.values()))
    fam = np.array([x for x in fam if np.isfinite(x)])
    q = float(np.quantile(fam, 0.975))
    return {"draws": int(len(fam)), "q975": round(q, 2), "median": round(float(np.median(fam)), 2),
            "threshold": round(max(MIN_THRESHOLD, q), 2)}


# ---------------------------------------------------------------- selftest

def _path(knots: list[tuple[int, float]], n: int) -> np.ndarray:
    xs, ys = zip(*knots)
    return np.interp(np.arange(n), xs, ys)


def selftest() -> int:
    # 52-week high: flat 10 for 300 rows, a close of 10.5 at row 300 -> event; another high at 310 is inside the
    # cooldown; one at 340 is not (it is fresh again after a dip below the prior max)
    x = np.full(400, 10.0)
    x[300] = 10.5
    x[310] = 10.6
    x[340] = 10.7
    c = pd.DataFrame({"A": x})
    got = np.flatnonzero(nh_flags(c)[:, 0]).tolist()
    assert got == [300, 340], got
    # without the close 250 rows back, row 300 is no event, so row 310 is the first one (no cooldown to sit in)
    y = x.copy()
    y[:60] = np.nan
    got = np.flatnonzero(nh_flags(pd.DataFrame({"A": y}))[:, 0]).tolist()
    assert got == [310, 340], got
    # weekly double bottom: P1 9.0 @15, T 10.5 @22, P2 9.1 @30, first close > 10.71 from week 32 on is week 35
    wb = _path([(0, 12.0), (14, 12.0), (15, 9.0), (22, 10.5), (30, 9.1), (36, 11.5), (50, 13.0)], 51)
    assert bottoms_week(wb) == [35], bottoms_week(wb)
    shallow = _path([(0, 12.0), (14, 12.0), (15, 9.0), (22, 9.6), (30, 9.1), (36, 11.5), (50, 13.0)], 51)
    assert bottoms_week(shallow) == [], "neckline less than 10% above the lows"
    feb = feb_window(pd.bdate_range("2021-01-01", "2021-04-30"), 20)
    # 2021-01-01 is a Friday: row 0's window is Jan 4 ~ Jan 29 (no February), row 10's reaches into February;
    # a late-March row's window stays in March / April; the last rows' windows run past the data (dropped)
    assert not feb[0] and feb[10] and not feb[-30] and feb[-5], (feb[0], feb[10], feb[-30], feb[-5])
    msg = "hand-built cases ok (52-week high 300 / 340, weekly double bottom week 35)"

    if (A_SHARE_SCRIPTS / "high52_eval.py").exists():
        sys.path.insert(0, str(A_SHARE_SCRIPTS))
        import high52_eval as h5
        import weekly_double_top_bottom_eval as wk

        rng = np.random.default_rng(11)
        days = pd.bdate_range("2015-01-01", periods=900)
        cols = [f"SH60{i:04d}" for i in range(40)]
        steps = rng.normal(0.0004, 0.02, (900, 40))
        cl = pd.DataFrame(20 * np.exp(np.cumsum(steps, axis=0)), index=days, columns=cols)
        cl = cl.mask(rng.random(cl.shape) < 0.03)
        op = cl * (1 + rng.normal(0, 0.005, cl.shape))
        amt = cl * 1e6
        mine = nh_flags(cl)
        theirs = h5.breakout_flags(cl, h5.prepare(op, cl, amt)).to_numpy()
        assert (mine == theirs).all(), f"{int((mine != theirs).sum())} cells differ from high52_eval"
        n_nh = int(mine.sum())
        n_wb, n_diff = 0, 0
        for _ in range(300):
            drift = rng.normal(0.0004, 0.001)
            d = 20 * np.exp(np.cumsum(rng.normal(drift, 0.02, 1500)))
            wkid = pd.bdate_range("2015-01-01", periods=1500).to_period("W-FRI").asi8
            hi_d, lo_d = d * 1.01, d * 0.99
            a1 = weekly(wkid, d, hi_d, lo_d)
            a2 = wk.weekly(wkid, d, hi_d, lo_d)
            assert all(np.array_equal(p, q) for p, q in zip(a1, a2)), "weekly bars differ"
            theirs_b = sorted(wk.events_week(a2[0], a2[1], a2[2])["BOT"])
            mine_b = bottoms_week(a1[0])
            n_wb += len(theirs_b)
            n_diff += int(mine_b != theirs_b)
        assert n_diff == 0, f"{n_diff} weekly series differ from weekly_double_top_bottom_eval"
        assert n_nh >= 20 and n_wb >= 20, (n_nh, n_wb)
        msg += (f"; parity with the A-share functions: 52-week highs {n_nh} events on a 900 x 40 panel with gaps, "
                f"weekly double bottoms {n_wb} events on 300 series, 0 differ")
    else:
        msg += "; A-share repo not found, parity skipped"
    print("selftest ok:", msg)
    return 0


# ---------------------------------------------------------------- main

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.count_only and OUTPUT.exists():
        print(f"{OUTPUT} exists: the verdict is made once. Read the file to see it again.")
        return 1

    w = load()
    days_all = w["close"].index
    last_ok = len(days_all) - max(HOLDS) - 2
    sel = (days_all >= SIGNAL_START) & (np.arange(len(days_all)) <= last_ok)
    days = days_all[sel]
    ev = {k: v[sel] for k, v in events(w).items()}
    keep = {H: ~feb_window(days_all, H)[sel] for H in HOLDS}
    sp = np.broadcast_to(w["sp500"], ev["NH"].shape)

    if args.count_only:
        m = w["member"].to_numpy()[sel]
        hist = w["close"].shift(LOOK).notna().to_numpy()[sel]
        print(f"broad_pit {w['close'].shape[1]} symbols; signal days {days[0].date()} ~ {days[-1].date()} ({len(days)}); "
              f"member-days with a 250-row history {hist[m].mean():.1%}")
        for k in FLAGS:
            e = pd.Series(ev[k].sum(axis=1), index=days)
            q = e[e > 0].groupby(e[e > 0].index.to_period("Q")).size()
            print(f"  {k}: {int(e.sum())} events ({int(ev[k].any(axis=0).sum())} symbols), event-day quarters "
                  f">= 5 days {int((q >= 5).sum())}/{len(q)}, S&P 500 (today's list) {int((ev[k] & sp).sum())}; by year "
                  f"{dict((str(y), int(v)) for y, v in e.groupby(e.index.year).sum().items())}")
        for H in HOLDS:
            f = item_flags("NH", H, ev["NH"], keep)
            e = pd.Series(f.sum(axis=1), index=days)
            q = e[e > 0].groupby(e[e > 0].index.to_period("Q")).size()
            print(f"  NH without February windows, H{H}: {int(f.sum())} events, quarters >= 5 days {int((q >= 5).sum())}/{len(q)}")
        return 0

    pct_all, res_all = percentiles(w)
    pct = {H: v[sel] for H, v in pct_all.items()}
    res = {H: v[sel] for H, v in res_all.items()}
    rng = np.random.default_rng(SEED)
    null = permutation(days, ev, pct, keep, rng)
    items = {k: stat(days, item_flags(f, H, ev[f], keep), pct[H]) for k, (f, H) in ITEMS.items()}
    for v in items.values():
        v["has_direction"] = has_direction(v, null["threshold"])
        v["replicates"] = bool(v["has_direction"] and v["t"] < 0)

    dv = (w["close"] * w["volume"]).rolling(20, min_periods=15).mean().where(w["member"])
    big = dv.ge(dv.quantile(2 / 3, axis=1), axis=0).to_numpy()[sel]
    c = w["close"]
    r5 = (c / c.shift(5) - 1).where(w["member"]).rank(axis=1, pct=True).to_numpy()[sel]
    hot = r5 >= 0.9
    listed = {}
    for k, (f, H) in ITEMS.items():
        fl = item_flags(f, H, ev[f], keep)
        listed[f"resid_{k}"] = stat(days, fl, res[H])
        listed[f"top_third_dollar_volume_{k}"] = stat(days, fl & big, pct[H])
        listed[f"sp500_today_{k}"] = stat(days, fl & sp, pct[H])
    for H in HOLDS:
        listed[f"NH_with_february_H{H}"] = stat(days, ev["NH"], pct[H])
        listed[f"NH_not_top10_5day_H{H}"] = stat(days, item_flags("NH", H, ev["NH"] & ~hot, keep), pct[H])
    listed["WB_H20"] = stat(days, ev["WB"], pct[20])

    def verdict(keys) -> str:
        if any(items[k]["replicates"] for k in keys):
            return "replicates (underperforms in both markets)"
        if any(items[k]["has_direction"] for k in keys):
            return "direction but positive (opposite to A-shares)"
        return "no direction (A-share-specific)"

    verdicts = {"new_52_week_high": verdict(("H1", "H2")), "weekly_double_bottom": verdict(("W2",))}
    OUTPUT.write_text(json.dumps({"null": null, "items": items, "listed": listed, "verdict": verdicts,
                                  "events": {k: int(v.sum()) for k, v in ev.items()}},
                                 ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"threshold |t| >= {null['threshold']} (null median {null['median']}, {null['draws']} draws)")
    for k, v in items.items():
        print(f"  {k}: {json.dumps(v, default=float)}")
    for k, v in listed.items():
        print(f"  [listed] {k}: {json.dumps(v, default=float)}")
    print(f"verdict: {verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
