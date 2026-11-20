r"""Replicating the A-share head-and-shoulders test on US stocks: after a close through the neckline, do head-and-
shoulders tops and bottoms both underperform here too?

Why test this
-------------
2026-11-20 in the A-share repo (Macd-Qlib-Analyzer, scripts/head_shoulders_eval.py, ledger head-shoulders) the
user asked whether head-and-shoulders confirmation and reversal had ever been tested. It had not been (the
pattern detectors either fired too rarely or could not report a breakout). Registered two-sided with its own
event definition, all four items came out significant in BOTH A-share samples, all in the UNDERperform direction:
                          S2 2007~2016 (threshold 3.43)      S1 2017~2026 (threshold 3.38)
    T1 top, H10           -0.0391 t -4.36                    -0.0222 t -3.53
    T2 top, H20           -0.0416 t -4.41                    -0.0271 t -4.19
    B1 bottom, H10        -0.0363 t -3.47                    -0.0483 t -7.52
    B2 bottom, H20        -0.0433 t -4.51                    -0.0679 t -8.48
(within-day percentile of the holding return minus 0.5, full A-share market incl. delistings.) The top lagging
is the textbook direction; the bottom lagging is the opposite of the textbook. Reported only there: residual
after the past 5/20/60-day return still negative (tops t -2.6 ~ -3.5, bottoms -1.7 ~ -4.3); buying when the shape
first becomes visible (no neckline needed) also lagged for both; large caps worse.
The ML-increment follow-up for tops (head-shoulders-increment) failed but was NOT absorbed: D -0.77% / 20 days,
t -1.72, about the same after removing high-volatility names. The user then asked (2026-11-20) for the US.
ledger check head and shoulders: pattern-detectors-us ran the A-share detector code (which does not require a
neckline break and fires on formation); no direction for any of the 29. New object here.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above.
- This repo: short-term reversal on broad about a third of the A-share size, absent on the S&P 500
  (reversal-us-broad); patterns have no direction (pattern-detectors-us); the A-share platform retest
  result did not replicate (platform-retest-us, t -0.71 / -0.53).
- No US head-and-shoulders return of any kind was computed before this was committed. The --count-only smoke
  (event counts) is recorded below.

Definitions (the A-share ones unchanged; differences marked *)
----------------------------------------------------------------
Each stock is walked over its own valid sessions; "session i" counts those.
    Universe  * broad_pit point-in-time members (monthly top 3000 by dollar volume, price >= $5; survivors
                only -- yfinance has no delisted names). A-shares: the full market incl. delistings.
    Data      * qlib us_data, fully adjusted open/high/low/close/volume from 2015-01-02. Sessions need close and
                open present and volume > 0.
    Pivots      close is the max (min) of closes [i-5, i+5], earliest on ties, window not flat -> high (low)
                pivot, known after session i+5.
    Sequence    pivots pushed in time order onto an alternating stack: same type as the top -> replace it if
                more extreme, otherwise drop; other type -> push. Whenever a high (low) is pushed or replaces
                the top, the last five are checked as a top (bottom).
    Top         LS (high), T1 (low), H (high), T2 (low), RS (high) with H >= max(LS, RS) x 1.03;
                min(LS, RS) / max(LS, RS) >= 0.90; min(LS, RS) >= max(T1, T2) x 1.03; T2 / T1 in [0.90, 1.10];
                LS to RS 20 ~ 120 sessions; the lowest close of the 30 sessions before LS < T1.
    Bottom      all highs and lows swapped (H <= min(LS, RS) x 0.97; max(LS, RS) <= min(T1, T2) x 0.97;
                the highest close of the 30 sessions before LS > T1).
    Neckline    the line through T1 and T2 (linear in session count).
    Event       from RS+5 (right shoulder confirmed) to RS+20, the first close < neckline x 0.98 (top) /
                > neckline x 1.02 (bottom). A close beyond the head first (top: > H, bottom: < H) cancels it.
                20-session cooldown per stock and type; the close 60 sessions earlier must exist.
    Event day * must be a broad_pit member day.
    Return    * close[s+H] / open[s+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic   percentile of the return among broad_pit members that day, minus 0.5; mean over the day's
                events -> quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; the A-share test used two separate samples).
    Threshold   top and bottom flags shifted by one common k for all stocks (circular over the signal period),
                |k| in [130, 600] sessions, 200 draws; 97.5th percentile of the per-draw max |t| over the four
                items, floored at 1.96. Same as the A-share test.

Pre-registered rules (written 2026-11-20, before any US head-and-shoulders return was computed)
---------------------------------------------------------------------------------------------
Family of 4, two-sided (as in the A-share test):
    T1  top, H = 10     T2  top, H = 20     B1  bottom, H = 10     B2  bottom, H = 20
An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of t
    3. both halves' means have the sign of t
    4. >= 8 valid quarters; fewer -> too few to judge
An item "replicates" = it has a direction AND it is negative (the A-share direction for all four).
Read separately for tops (T1 or T2) and bottoms (B1 or B2).

Reported only
-------------
- Residual (daily cross-sectional OLS over members on the past 5/20/60-day return percentiles and squares).
- Shape visible (RS+5, whether or not the neckline breaks); neckline retest after the break (within 15
  sessions the high (low) comes back to neckline x 0.98 (x 1.02) and the close stays on the broken side;
  cancelled by a close beyond the head or 2% back across the neckline).
- Top third by 20-day mean dollar volume among members that day; S&P 500 members (today's list -- not
  point-in-time).

Decided in advance
------------------
- Tops replicate -> "a head-and-shoulders top breaking its neckline lags" holds in both markets. DSA currently
  strips the A-share head-and-shoulders-top exception from US prompts; the note could be extended to US bearish
  reasons (user's call). No ML follow-up here (the US ML list is a small/mid-cap avoid list).
- Bottoms replicate -> "a head-and-shoulders bottom breakout is not a buy point" holds in both markets; DSA's US
  rule already tags it "patterns have no direction" -- the wording could be sharpened (user's call).
- A direction but positive -> the pattern works on US stocks, opposite to A-shares; ledger entry; any use is the
  user's call plus a forward review. Does not reopen the A-share line.
- No direction -> the A-share result is A-share-specific; nothing changes in either repo.

Smoke (--count-only, run while writing these rules; no returns read)
--------------------------------------------------------------------
broad_pit 4,437 symbols with data; signal days 2016-01-04 ~ 2026-10-08 (2,707). Parameters unchanged by it.
    TOP  neckline breaks   3,875 events (2,240 symbols), 42/43 valid quarters   (A-shares S1: 8,256)
    BOT  neckline breaks   4,189 (2,293 symbols), 42/44                         (A-shares S1: 6,759)
    shape visible TOP_S / BOT_S 8,089 / 7,889; neckline retest TOP_R / BOT_R 2,707 / 2,750
    S&P 500 (today's list) TOP / BOT 447 / 454
Per year TOP 159 (2016) ~ 559 (2022), BOT 153 (2016) ~ 677 (2022): thin early (broad_pit starts 2016-01 and
the 30-session pre-pattern window plus a 20 ~ 120-session pattern need history), otherwise even.

Result (2026-11-20; registered 79ad294; 4,437 broad_pit symbols, 200 common-shift draws; threshold |t| >= 3.00,
null median 1.46)
------------------------------------------------------------------------------------------------------------
**Bottoms replicate: a head-and-shoulders bottom breaking out above its neckline is followed by UNDERperformance
on US stocks too (opposite to the textbook, same as A-shares). Tops do not reach the bar: negative but not
significant, so "the top lags" is A-share-only by the registered rule.**
    T1 top H10      -0.0149  t -1.74  64% of 42 quarters  halves -0.0020 / -0.0278   no direction  (A: -4.36 / -3.53)
    T2 top H20      -0.0240  t -2.91  64% of 42           halves -0.0205 / -0.0276   no direction  (A: -4.41 / -4.19)
    B1 bottom H10   -0.0364  t -4.56  76% of 42           halves -0.0488 / -0.0240   REPLICATES    (A: -3.47 / -7.52)
    B2 bottom H20   -0.0341  t -3.87  69% of 42           halves -0.0456 / -0.0225   REPLICATES    (A: -4.51 / -8.48)
Reported only (cannot overturn the above):
- Residual (past 5/20/60-day control): tops -0.0102 (t -1.32) / -0.0166 (t -2.20); bottoms -0.0231 (t -2.95) /
  -0.0176 (t -2.03). The bottom lag is partly short-term reversal, partly not -- as in A-shares.
- Shape visible (no neckline needed): tops -0.0017 (t -0.22) / -0.0148 (t -2.18); bottoms -0.0126 (t -2.01) /
  -0.0147 (t -2.81).
- Neckline retest: tops -0.0203 (t -2.47) / -0.0276 (t -3.71); bottoms -0.0275 (t -3.90) / -0.0290 (t -3.90).
- Top third by dollar volume: no direction for either (tops t -0.85 / -0.69, bottoms -0.99 / -0.29) -- the
  effect lives in small / mid caps here (A-shares: large caps were worse).
- S&P 500 members (TODAY's list): tops +0.0016 / +0.0139 (|t| < 0.9); bottoms +0.0123 (t +0.80) / +0.0415
  (t +2.61). Survivorship-exposed (names whose breakouts worked grew into the index) and not evidence, but it
  does mean nothing here says the bottom lag reaches large caps.
Handling (decided in advance): bottoms replicate -> DSA's US rule (currently "patterns have no direction") could
be sharpened for head-and-shoulders bottoms (user's call; note the effect is small/mid-cap). Tops no direction ->
nothing changes; DSA already strips the A-share head-and-shoulders-top exception from US prompts.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_head_shoulders.py --count-only
    .venv/Scripts/python scripts/replicate_head_shoulders.py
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

from replicate_platform_retest import has_direction, percentiles, stat  # noqa: E402
from skill_eval import QLIB_DATA_DIR  # noqa: E402

logger = logging.getLogger("replicate_head_shoulders")

OUTPUT = REPO / "docs" / "replicate_head_shoulders.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
HOLDS = (10, 20)
K = 5
HEAD, SYM, SH_NECK, NECK = 0.03, 0.90, 0.03, 0.10
SPAN_MIN, SPAN_MAX, PRIOR = 20, 120, 30
BRK, LOOKAHEAD, RETEST, COOLDOWN, HIST = 0.02, 20, 15, 20, 60
MIN_SHIFT, MAX_SHIFT, DRAWS = 130, 600, 200
MIN_THRESHOLD = 1.96
SEED = 20261120
ITEMS = {"T1": ("TOP", 10), "T2": ("TOP", 20), "B1": ("BOT", 10), "B2": ("BOT", 20)}
FLAGS = ("TOP", "BOT", "TOP_S", "BOT_S", "TOP_R", "BOT_R")


# ---------------------------------------------------------------- data

def load() -> dict:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    inst = D.instruments("broad_pit")
    spans = D.list_instruments(inst, start_time=DATA_START, as_list=False)
    frame = D.features(inst, ["$open", "$high", "$low", "$close", "$volume"], start_time=DATA_START)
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
    logger.info("loaded %d broad_pit symbols, %s ~ %s", len(cols), dates[0].date(), dates[-1].date())
    return w


# ---------------------------------------------------------------- events (mirror of head_shoulders_eval.events)

def pivots(x: np.ndarray) -> list[tuple[int, int]]:
    if len(x) < 2 * K + 1:
        return []
    win = sliding_window_view(x, 2 * K + 1)
    flat = win.max(axis=1) == win.min(axis=1)
    hi = np.flatnonzero((win.argmax(axis=1) == K) & ~flat) + K
    lo = np.flatnonzero((win.argmin(axis=1) == K) & ~flat) + K
    return sorted([(int(i), 1) for i in hi] + [(int(i), -1) for i in lo])


def is_pattern(t: int, x: np.ndarray, five) -> bool:
    (a, LS), (b, T1), (_, H), (d, T2), (e, RS) = five
    if not (SPAN_MIN <= e - a <= SPAN_MAX and a >= PRIOR and 1 - NECK <= T2 / T1 <= 1 + NECK):
        return False
    lo_sh, hi_sh = min(LS, RS), max(LS, RS)
    if lo_sh / hi_sh < SYM:
        return False
    if t == 1:
        return H >= hi_sh * (1 + HEAD) and lo_sh >= max(T1, T2) * (1 + SH_NECK) and x[a - PRIOR:a].min() < T1
    return H <= lo_sh * (1 - HEAD) and hi_sh <= min(T1, T2) * (1 - SH_NECK) and x[a - PRIOR:a].max() > T1


def events(w: dict) -> dict[str, np.ndarray]:
    c = w["close"]
    cn, hn, ln = c.to_numpy(), w["high"].to_numpy(), w["low"].to_numpy()
    hist = c.shift(HIST).notna().to_numpy()
    out = {f: np.zeros(cn.shape, dtype=bool) for f in FLAGS}
    for j in range(cn.shape[1]):
        pos = np.flatnonzero(np.isfinite(cn[:, j]))
        x, hi, lo = cn[pos, j], hn[pos, j], ln[pos, j]
        n = len(x)
        last = {f: -10 ** 9 for f in FLAGS}

        def mark(f: str, i: int) -> None:
            if i - last[f] >= COOLDOWN and hist[pos[i], j]:
                out[f][pos[i], j] = True
                last[f] = i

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
            if len(stack) < 5:
                continue
            five = [(p[0], p[2]) for p in stack[-5:]]
            if not is_pattern(t, x, five):
                continue
            (_, _), (b, T1), (_, H), (d, T2), (e, _) = five
            top = t == 1
            name = "TOP" if top else "BOT"
            s0 = e + K
            if s0 >= n:
                continue
            mark(name + "_S", s0)

            def neck(s: int) -> float:
                return T1 + (T2 - T1) * (s - b) / (d - b)

            for s in range(e + 1, min(e + LOOKAHEAD + 1, n)):
                if (x[s] > H) if top else (x[s] < H):
                    break
                if s < s0:
                    continue
                if (x[s] < neck(s) * (1 - BRK)) if top else (x[s] > neck(s) * (1 + BRK)):
                    mark(name, s)
                    for r in range(s + 1, min(s + RETEST + 1, n)):
                        nk = neck(r)
                        if top:
                            if x[r] > H or x[r] > nk * (1 + BRK):
                                break
                            if hi[r] >= nk * (1 - BRK) and x[r] < nk:
                                mark("TOP_R", r)
                                break
                        else:
                            if x[r] < H or x[r] < nk * (1 - BRK):
                                break
                            if lo[r] <= nk * (1 + BRK) and x[r] > nk:
                                mark("BOT_R", r)
                                break
                    break
    m = w["member"].to_numpy()
    return {k: v & m for k, v in out.items()}


def permutation(days, ev, pct, rng) -> dict:
    ks = rng.choice(np.r_[np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)], size=DRAWS, replace=False)
    fam = []
    for k in ks:
        rolled = {f: np.roll(ev[f], int(k), axis=0) for f in ("TOP", "BOT")}
        fam.append(max(abs(stat(days, rolled[f], pct[H])["t"]) for f, H in ITEMS.values()))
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
    ev = {k: v[sel] for k, v in events(w).items()}

    if args.count_only:
        print(f"broad_pit {w['close'].shape[1]} symbols; signal days {days[0].date()} ~ {days[-1].date()} ({len(days)})")
        for k in FLAGS:
            e = pd.Series(ev[k].sum(axis=1), index=days)
            q = e[e > 0].groupby(e[e > 0].index.to_period("Q")).size()
            print(f"  {k}: {int(e.sum())} events ({int(ev[k].any(axis=0).sum())} symbols), valid quarters "
                  f"{int((q >= 5).sum())}/{len(q)}; by year "
                  f"{dict((str(y), int(v)) for y, v in e.groupby(e.index.year).sum().items())}")
        print(f"  S&P 500 (today's list) TOP / BOT events: {int(ev['TOP'][:, w['sp500']].sum())} / "
              f"{int(ev['BOT'][:, w['sp500']].sum())}")
        return 0

    pct_all, res_all = percentiles(w)
    pct = {H: v[sel] for H, v in pct_all.items()}
    res = {H: v[sel] for H, v in res_all.items()}
    rng = np.random.default_rng(SEED)
    null = permutation(days, ev, pct, rng)
    items = {k: stat(days, ev[f], pct[H]) for k, (f, H) in ITEMS.items()}
    for v in items.values():
        v["has_direction"] = has_direction(v, null["threshold"])
        v["replicates"] = bool(v["has_direction"] and v["t"] < 0)
    dv = (w["close"] * w["volume"]).rolling(20, min_periods=15).mean().where(w["member"])
    big = dv.ge(dv.quantile(2 / 3, axis=1), axis=0).to_numpy()[sel]
    sp = np.broadcast_to(w["sp500"], ev["TOP"].shape)
    listed = {}
    for f in ("TOP", "BOT"):
        for H in HOLDS:
            listed[f"resid_{f}_H{H}"] = stat(days, ev[f], res[H])
            listed[f"shape_{f}_S_H{H}"] = stat(days, ev[f + "_S"], pct[H])
            listed[f"retest_{f}_R_H{H}"] = stat(days, ev[f + "_R"], pct[H])
            listed[f"top_third_dollar_volume_{f}_H{H}"] = stat(days, ev[f] & big, pct[H])
            listed[f"sp500_today_{f}_H{H}"] = stat(days, ev[f] & sp, pct[H])

    def verdict(keys) -> str:
        if any(items[k]["replicates"] for k in keys):
            return "replicates (underperforms in both markets)"
        if any(items[k]["has_direction"] for k in keys):
            return "direction but positive (opposite to A-shares)"
        return "no direction (A-share-specific)"

    verdicts = {"tops": verdict(("T1", "T2")), "bottoms": verdict(("B1", "B2"))}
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
