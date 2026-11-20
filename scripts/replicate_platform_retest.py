r"""Replicating the A-share "platform breakout, then pullback" test on US stocks: does buying the retest of a
broken platform top underperform here too?

Why test this
-------------
2026-11-19 in the A-share repo (Macd-Qlib-Analyzer, scripts/platform_retest_eval.py, ledger platform-retest)
the user asked whether the textbook bullish pattern "breakout from a base, pull back to the old top, hold it,
buy" had been tested. It had not; registered two-sided, it came out significant in BOTH A-share samples in
the UNDERperform direction:
    S2 2007~2016 (threshold 2.55)   R1 H10 -0.0344 t -3.46   R2 H20 -0.0511 t -4.70
    S1 2017~2026 (threshold 3.85)   R1 H10 -0.0361 t -7.02   R2 H20 -0.0369 t -7.15
(within-day percentile of the holding return minus 0.5, full A-share market incl. delistings.)
Reported only there: still negative after controlling for the past 5/20/60-day return (t -3.4 ~ -4.4);
buying on the breakout day itself was worse (t -7 ~ -10); failed breakouts (closing back inside the base)
also lagged and LESS than retests; low-volume retests no better; large caps worse.
The ML-increment follow-up (platform-retest-increment) failed: in the 2023+ ML windows the existing vetoes
already absorb it. The user then asked (2026-11-19) to check the US.
ledger check breakout / pullback / retest: replicate_patterns (pattern-detectors-us) found no direction for
29 detectors, but those fire on pattern formation, not on a retest of a broken base. New object here.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above.
- This repo: short-term reversal holds on broad at about a third of the A-share size and is absent on the
  S&P 500 (reversal-us-broad); patterns have no direction (pattern-detectors-us); gap edges / S-R levels no
  direction (gap-fill-us, sr-levels-us).
- No US platform / retest return of any kind was computed before this was committed. The --count-only smoke
  (event counts) is recorded below.

Definitions (the A-share ones unchanged; differences marked *)
----------------------------------------------------------------
    Universe  * broad_pit point-in-time members (monthly top 3000 by dollar volume, price >= $5; survivors
                only -- yfinance has no delisted names). A-shares: the full market incl. delistings.
    Data      * qlib us_data, fully adjusted open/low/close/volume from 2015-01-02. Sessions need close and
                open present and volume > 0.
    Platform    the 30 sessions before the breakout day b all have a close; top P = their max close,
                bottom = min close, P / bottom - 1 <= 15%; the close 60 sessions before b exists.
    Breakout    close[b] >= P x 1.02; 20-session cooldown per stock between breakouts.
    After       look at b+1 ~ b+15 in order, first one wins, at most one event per breakout:
                  F (failed)  close[s] < P x 0.97
                  R (retest)  s >= b+2, max close over b ~ s-1 >= P x 1.05 (moved away first),
                              low[s] <= P x 1.02, close[s] >= P
    Event day * s must be a broad_pit member day.
    Return    * close[s+H] / open[s+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic   percentile of the return among broad_pit members that day, minus 0.5; mean over the day's
                events -> quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; the A-share test used two separate samples).
    Threshold   event flags shifted by one common k for all stocks (circular over the signal period),
                |k| in [130, 600] sessions, 200 draws; 97.5th percentile of the per-draw max |t| over the two
                items, floored at 1.96. Same as the A-share test.

Pre-registered rules (written 2026-11-19, before any US platform / retest return was computed)
------------------------------------------------------------------------------------------------
Family of 2, two-sided (as in the A-share test):
    R1  retest R, H = 10        R2  retest R, H = 20
An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of t
    3. both halves' means have the sign of t
    4. >= 8 valid quarters; fewer -> too few to judge
Replicates = an item has a direction AND it is negative (the A-share direction).

Reported only
-------------
- Residual (daily cross-sectional OLS over members on the past 5/20/60-day return percentiles and squares).
- F (failed breakout) H10 / H20, raw and residual; breakout-day buy (b+1 open) H10 / H20.
- Low-volume retests (volume[s] < volume[b]); top third by 20-day mean dollar volume among members that day;
  long platform (60 sessions, <= 20%); S&P 500 members (today's list -- not point-in-time).

Decided in advance
------------------
- R1 or R2 replicates (negative) -> "retest is not a buy point" holds in both markets. The US report has no
  breakout / retest wording to change; DSA's tested_signals note for US bullish reasons may cite it (user's
  call). An ML-increment check in this repo would be a new registration (the US ML list is a small/mid-cap
  avoid list, so the question is different).
- A direction but positive -> the pattern works on US stocks, opposite to A-shares; ledger entry; any use
  is the user's call plus a forward review. Does not reopen the A-share line.
- No direction -> the A-share result is A-share-specific (like overheating and the reversal family);
  nothing changes in either repo.

Smoke (--count-only, run while writing these rules; no returns read)
--------------------------------------------------------------------
broad_pit 4,437 symbols with data (the broad_pit series starts 2016-01-04, so the 60-session history rule
leaves the first quarter thin); signal days 2016-01-04 ~ 2026-10-08 (2,707).
    B breakouts   43,554 events (3,561 symbols), 43/44 valid quarters
    R retests     12,548 (3,038 symbols), 43/43     -- 28.8% of breakouts (A-shares: 39%)
    F failed       9,606 (2,897 symbols), 42/43     -- 22.1% of breakouts
    Rs low-volume  9,098;  long platform R / F / B 5,659 / 4,206 / 21,628;  S&P 500 (today's list) R 2,181
Per year R 688 (2016) ~ 1,606 (2021): far more even than A-shares (no bull-year bunching).

Result (2026-11-19; registered 9349691; 4,437 broad_pit symbols, 200 common-shift draws; threshold |t| >= 4.93,
null median 2.54)
------------------------------------------------------------------------------------------------------------
**No direction. The A-share result does not replicate: on US stocks a retest of a broken base is followed by
neither out- nor underperformance. "Retest underperforms" is A-share-specific; nothing changes in either repo.**
    R1 H10   -0.0040  t -0.71  54% of 43 quarters  halves -0.0115 / +0.0032   (A-shares t -3.46 / -7.02)
    R2 H20   -0.0028  t -0.53  56% of 43           halves -0.0079 / +0.0020   (A-shares t -4.70 / -7.15)
Reported only (cannot overturn the above):
- Residual (past 5/20/60-day control): H10 -0.0019 (t -0.39), H20 +0.0006 (t +0.13).
- Failed breakouts: H10 +0.0049 (t +0.87), H20 +0.0056 (t +0.96) -- no penalty for falling back into the base.
- Breakout-day buy: H10 -0.0073 (t -1.88), H20 -0.0071 (t -1.56), weaker in the second half -- a faint echo of
  the A-share "buying the breakout lags", far below any bar (A-shares t -7 ~ -10).
- Low-volume retests -0.0044 / -0.0039 (|t| < 0.8); top third by dollar volume +0.0055 / -0.0019; long platform
  +0.0005 / +0.0048 -- nothing.
- S&P 500 members (TODAY's list): +0.0235 (t +2.45) / +0.0329 (t +3.39), 67% / 69% of quarters. Not evidence:
  today's list is exactly where survivorship bites this pattern hardest (names whose breakouts kept working
  grew into the index; failures dropped out). Testing it would need point-in-time S&P membership.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_platform_retest.py --count-only
    .venv/Scripts/python scripts/replicate_platform_retest.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import HALF_SPLIT, MAX_ABS_RETURN, MIN_EVENT_DAYS, MIN_QUARTER_SHARE, QLIB_DATA_DIR  # noqa: E402

logger = logging.getLogger("replicate_platform_retest")

OUTPUT = REPO / "docs" / "replicate_platform_retest.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
HOLDS = (10, 20)
ITEMS = {"R1": 10, "R2": 20}
MAIN = (30, 0.15)
LONG = (60, 0.20)
BREAK, TOUCH, FAIL, AWAY = 1.02, 1.02, 0.97, 1.05
LOOKAHEAD, COOLDOWN, HIST = 15, 20, 60
MIN_SHIFT, MAX_SHIFT, DRAWS = 130, 600, 200
MIN_THRESHOLD = 1.96
MIN_QUARTERS = 8
SEED = 20261119


# ---------------------------------------------------------------- data

def load() -> dict:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    inst = D.instruments("broad_pit")
    spans = D.list_instruments(inst, start_time=DATA_START, as_list=False)
    frame = D.features(inst, ["$open", "$low", "$close", "$volume"], start_time=DATA_START)
    frame.columns = ["open", "low", "close", "volume"]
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
    for f in ("open", "low", "close"):
        w[f] = w[f].where(valid)
    w["member"] = pd.DataFrame(member & valid, index=dates, columns=cols)
    sp = D.list_instruments(D.instruments("sp500"), as_list=True)
    w["sp500"] = cols.isin(sp)
    logger.info("loaded %d broad_pit symbols, %s ~ %s", len(cols), dates[0].date(), dates[-1].date())
    return w


# ---------------------------------------------------------------- events (mirror of platform_retest_eval.events)

def events(w: dict, W: int, rng_max: float) -> dict[str, np.ndarray]:
    c = w["close"]
    top = c.shift(1).rolling(W, min_periods=W).max().to_numpy()
    bot = c.shift(1).rolling(W, min_periods=W).min().to_numpy()
    cn, ln, vn = c.to_numpy(), w["low"].to_numpy(), w["volume"].to_numpy()
    hist = c.shift(HIST).notna().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        brk = hist & (top / bot - 1 <= rng_max) & (cn >= top * BREAK)
    n = cn.shape[0]
    R, F, B, Rs = (np.zeros(cn.shape, dtype=bool) for _ in range(4))
    for j in range(cn.shape[1]):
        last = -10 ** 9
        for b in np.flatnonzero(brk[:, j]):
            if b - last <= COOLDOWN:
                continue
            last = b
            B[b, j] = True
            P = top[b, j]
            peak = cn[b, j]
            for s in range(b + 1, min(b + LOOKAHEAD + 1, n)):
                cs = cn[s, j]
                if not np.isfinite(cs):
                    continue
                if cs < P * FAIL:
                    F[s, j] = True
                    break
                if s >= b + 2 and peak >= P * AWAY and ln[s, j] <= P * TOUCH and cs >= P:
                    R[s, j] = True
                    if vn[s, j] < vn[b, j]:
                        Rs[s, j] = True
                    break
                peak = max(peak, cs)
    m = w["member"].to_numpy()
    return {k: v & m for k, v in {"R": R, "F": F, "B": B, "Rs": Rs}.items()}


# ---------------------------------------------------------------- returns

def percentiles(w: dict) -> tuple[dict, dict]:
    c, o, member = w["close"], w["open"], w["member"]
    pct, res = {}, {}
    ranks = {p: ((c / c.shift(p) - 1).where(member).rank(axis=1, pct=True) - 0.5).to_numpy() for p in (5, 20, 60)}
    for H in HOLDS:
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


def daily_mean(flags: np.ndarray, vals: np.ndarray) -> np.ndarray:
    ok = flags & np.isfinite(vals)
    cnt = ok.sum(axis=1)
    s = np.where(ok, vals, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / cnt, np.nan)


def stat(days: pd.DatetimeIndex, flags: np.ndarray, vals: np.ndarray) -> dict:
    d = pd.Series(daily_mean(flags, vals), index=days).dropna()
    g = d.groupby(d.index.to_period("Q"))
    q = g.mean()[g.size() >= MIN_EVENT_DAYS]
    n = len(q)
    if n < 3:
        return {"mean": float("nan"), "t": float("nan"), "quarters": n}
    sd = q.std(ddof=1)
    t = float(q.mean() / (sd / np.sqrt(n))) if sd > 0 else float("nan")
    sign = 1 if t >= 0 else -1
    first = q[q.index.start_time < HALF_SPLIT]
    second = q[q.index.start_time >= HALF_SPLIT]
    return {"mean": round(float(q.mean()), 4), "t": round(t, 2), "quarters": n,
            "share_same": round(float(((q * sign) > 0).mean()), 3),
            "halves": [round(float(first.mean()), 4), round(float(second.mean()), 4)],
            "event_days": int(d.size), "events": int(flags.sum())}


def has_direction(d: dict, threshold: float) -> bool:
    if d["quarters"] < MIN_QUARTERS or not np.isfinite(d["t"]):
        return False
    sign = np.sign(d["t"])
    return bool(abs(d["t"]) >= threshold and d["share_same"] >= MIN_QUARTER_SHARE
                and all(np.sign(h) == sign for h in d["halves"]))


def permutation(days, flags, pct, rng) -> dict:
    ks = rng.choice(np.r_[np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)], size=DRAWS, replace=False)
    fam = []
    for k in ks:
        f = np.roll(flags, int(k), axis=0)
        fam.append(max(abs(stat(days, f, pct[H])["t"]) for H in ITEMS.values()))
    fam = np.array([x for x in fam if np.isfinite(x)])
    q = float(np.quantile(fam, 0.975))
    return {"draws": int(len(fam)), "q975": round(q, 2), "median": round(float(np.median(fam)), 2),
            "threshold": round(max(MIN_THRESHOLD, q), 2)}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()
    if not args.count_only and OUTPUT.exists():
        print(f"{OUTPUT} exists: the verdict is made once. Read the file to see it again.")
        return 1

    w = load()
    days_all = w["close"].index
    last_ok = len(days_all) - max(HOLDS) - 2
    sel = (days_all >= SIGNAL_START) & (np.arange(len(days_all)) <= last_ok)
    days = days_all[sel]
    ev = {k: v[sel] for k, v in events(w, *MAIN).items()}
    ev_long = {k: v[sel] for k, v in events(w, *LONG).items()}

    if args.count_only:
        print(f"broad_pit {w['close'].shape[1]} symbols; signal days {days[0].date()} ~ {days[-1].date()} ({len(days)})")
        for k in ("B", "R", "F", "Rs"):
            e = pd.Series(ev[k].sum(axis=1), index=days)
            q = e[e > 0].groupby(e[e > 0].index.to_period("Q")).size()
            print(f"  {k}: {int(e.sum())} events ({int(ev[k].any(axis=0).sum())} symbols), valid quarters "
                  f"{int((q >= MIN_EVENT_DAYS).sum())}/{len(q)}; by year "
                  f"{dict((str(y), int(v)) for y, v in e.groupby(e.index.year).sum().items())}")
        print(f"  share of breakouts ending in R / F: {ev['R'].sum() / ev['B'].sum():.1%} / {ev['F'].sum() / ev['B'].sum():.1%}")
        print(f"  long platform R / F / B: {int(ev_long['R'].sum())} / {int(ev_long['F'].sum())} / {int(ev_long['B'].sum())}")
        print(f"  S&P 500 (today's list) R events: {int(ev['R'][:, w['sp500']].sum())}")
        return 0

    pct_all, res_all = percentiles(w)
    pct = {H: v[sel] for H, v in pct_all.items()}
    res = {H: v[sel] for H, v in res_all.items()}
    rng = np.random.default_rng(SEED)
    null = permutation(days, ev["R"], pct, rng)
    items = {k: stat(days, ev["R"], pct[H]) for k, H in ITEMS.items()}
    for v in items.values():
        v["has_direction"] = has_direction(v, null["threshold"])
        v["replicates"] = bool(v["has_direction"] and v["t"] < 0)
    dv = (w["close"] * w["volume"]).rolling(20, min_periods=15).mean().where(w["member"])
    big = dv.ge(dv.quantile(2 / 3, axis=1), axis=0).to_numpy()[sel]
    sp = np.broadcast_to(w["sp500"], ev["R"].shape)
    listed = {}
    for H in HOLDS:
        listed[f"resid_R_H{H}"] = stat(days, ev["R"], res[H])
        listed[f"fail_F_H{H}"] = stat(days, ev["F"], pct[H])
        listed[f"resid_F_H{H}"] = stat(days, ev["F"], res[H])
        listed[f"breakout_day_H{H}"] = stat(days, ev["B"], pct[H])
        listed[f"low_volume_R_H{H}"] = stat(days, ev["Rs"], pct[H])
        listed[f"top_third_dollar_volume_R_H{H}"] = stat(days, ev["R"] & big, pct[H])
        listed[f"long_platform_R_H{H}"] = stat(days, ev_long["R"], pct[H])
        listed[f"sp500_today_R_H{H}"] = stat(days, ev["R"] & sp, pct[H])
    verdict = ("replicates (retest underperforms in both markets)" if any(v["replicates"] for v in items.values())
               else "direction but positive (opposite to A-shares)" if any(v["has_direction"] for v in items.values())
               else "no direction (A-share-specific)")
    OUTPUT.write_text(json.dumps({"null": null, "items": items, "listed": listed, "verdict": verdict,
                                  "events": {k: int(v.sum()) for k, v in ev.items()}},
                                 ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"threshold |t| >= {null['threshold']} (null median {null['median']}, {null['draws']} draws)")
    for k, v in items.items():
        print(f"  {k}: {json.dumps(v, default=float)}")
    for k, v in listed.items():
        print(f"  [listed] {k}: {json.dumps(v, default=float)}")
    print(f"verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
