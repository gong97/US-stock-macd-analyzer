r"""Replicating the A-share triangle tests on US stocks: after a close 2% above the upper line, do symmetrical
(converging) triangles and ascending (flat-top) triangles underperform here too?

Why test this
-------------
2026-11-22 in the A-share repo (Macd-Qlib-Analyzer) two pre-registered tests, full A-share market incl. delistings,
two separate samples, family of 4 each, two-sided:
- scripts/pennant_triangle_eval.py (ledger pennant-triangle): the symmetrical triangle in an uptrend holds, in the
  UNDERperform direction (opposite to the textbook); the bull pennant does not (its lag is the pole's run-up).
- scripts/flag_ascending_triangle_eval.py (ledger flag-ascending-triangle): the ascending triangle holds, also
  UNDERperforming; the parallel bull flag does not.
                              S2 2007~2016                    S1 2017~2026
    C1 symmetrical, H10       -0.0484 t -6.87 (thr 2.75)      -0.0509 t -6.51 (thr 2.79)
    C2 symmetrical, H20       -0.0462 t -5.48                 -0.0614 t -7.86
    A1 ascending, H10         -0.0510 t -5.73 (thr 2.61)      -0.0447 t -5.37 (thr 3.10)
    A2 ascending, H20         -0.0559 t -6.10                 -0.0523 t -7.19
(within-day percentile of the holding return minus 0.5.) Reported only there: the residual after the past
5/20/60-day return stays negative (symmetrical -4.45 / -3.75, -2.92 / -3.49; ascending -3.16 / -3.29, -1.68 / -2.80,
roughly halved in S1); the top third by turnover is worse for both; in raw terms a breakout lags the same-day
market median by about 0.5 point over 10 sessions and 1 point over 20, beating it 45% ~ 47% of the time.
The A-share handling says: an item holds -> replicate on US stocks (both triangles together). The user asked for
it 2026-11-22.
ledger check here: pattern-detectors-us ran the A-share detector code (ASCENDING_TRIANGLE, SYMMETRICAL_TRIANGLE_UP
among 29, formation-based, no breakout rule): no direction for any. No triangle test with these definitions.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above, plus the A-share pattern-breadth-timing result (market-level, not relevant here).
- This repo: head-and-shoulders bottoms and the user W bottom replicate (underperform) but only in small / mid caps,
  no direction in the top third by dollar volume; head-and-shoulders tops below the bar; platform retest does not
  replicate (t -0.71 / -0.53); short-term reversal on broad is about a third of the A-share size and absent on the
  S&P 500 (reversal-us-broad).
- No US triangle return of any kind was computed before this was committed. Event counts (--count-only) below.

Definitions (the A-share ones unchanged; differences marked *)
----------------------------------------------------------------
Each stock is walked over its own valid sessions; "session i" counts those. All on adjusted closes.
    Universe  * broad_pit point-in-time members (monthly top 3000 by dollar volume, price >= $5; survivors only).
    Data      * qlib us_data from 2015-01-02; sessions need close and open present and volume > 0.
    Pivots      close is the max (min) of closes [i-5, i+5], earliest on ties, window not flat -> high (low) pivot,
                known after session i+5 (replicate_head_shoulders.pivots).
    Sequence    pivots pushed in time order onto an alternating stack: same type as the top -> replace it if more
                extreme, otherwise drop; other type -> push. Whenever a low is pushed or replaces the top, the last
                four are read as H1 (high), L1 (low), H2 (high), L2 (low).
    ST symmetrical triangle in an uptrend:
                H2 < H1 and L2 > L1; H1 to L2 15 ~ 60 sessions; close[H1] >= close[H1 - 20] x 1.10;
                (H1 - L1) / H1 >= 5%. Upper line through H1, H2; lower line through L1, L2. Converging: the width
                at L2 (upper(L2) - L2) is > 0 and <= 50% of the width at H1 (H1 - lower(H1)).
                Event: from L2+5 (visible) to L2+20, and not past the apex, the first close > upper line x 1.02.
                A close below the lower line first cancels it.
    AT ascending triangle:
                min(H1, H2) / max(H1, H2) >= 0.98, top R = max(H1, H2); L2 >= L1 x 1.02; (H1 - L1) / H1 >= 5%;
                H1 to L2 20 ~ 60 sessions. Lower line through L1, L2; apex = where it reaches R.
                Event: from L2+5 to L2+20, not past the apex, the first close > R x 1.02. A close below the lower
                line first cancels it.
    Both        20-session cooldown per stock and type; the close 60 sessions earlier must exist.
    Event day * must be a broad_pit member day.
    Return    * close[s+H] / open[s+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic   percentile of the return among broad_pit members that day, minus 0.5; mean over the day's events ->
                quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; the A-share test used two separate samples).
    Threshold   ST and AT flags shifted by one common k for all stocks (circular over the signal period), |k| in
                [130, 600] sessions, 200 draws; 97.5th percentile of the per-draw max |t| over the four items,
                floored at 1.96. Same as the A-share tests.

Pre-registered rules (written 2026-11-22, before any US triangle return was computed)
--------------------------------------------------------------------------------------
Family of 4, two-sided (as in the A-share tests):
    C1  symmetrical, H = 10     C2  symmetrical, H = 20     A1  ascending, H = 10     A2  ascending, H = 20
An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of t
    3. both halves' means have the sign of t
    4. >= 8 valid quarters; fewer -> too few to judge
An item "replicates" = it has a direction AND it is negative (the A-share direction for all four).
Read separately for symmetrical (C1 or C2) and ascending (A1 or A2).

Reported only
-------------
- Residual (daily cross-sectional OLS over members on the past 5/20/60-day return percentiles and squares).
- Top third by 20-day mean dollar volume among members that day; S&P 500 members (today's list -- not point-in-time).
- Overlap: AT events with an ST event within 20 sessions either side.

Decided in advance
------------------
- A triangle replicates -> "a triangle breakout is not a buy point" holds in both markets. DSA's US rule currently
  tags triangles "patterns have no direction" -- the wording could be sharpened (user's call). The US ML list is a
  small/mid-cap avoid list, so no ML follow-up here.
- A direction but positive -> the pattern works on US stocks, opposite to A-shares; ledger entry; any use is the
  user's call plus a forward review. Does not reopen the A-share lines.
- No direction -> the A-share result is A-share-specific; nothing changes in either repo.

Implementation check (no qlib)
------------------------------
--selftest: the hand-built cases of the A-share selftests (ascending: H1 12.0@40 / L1 10.5@52 / H2 11.95@64 /
L2 11.2@76 -> first close > 12.24 at session 87; a lower H2 or a flat L2 gives none; symmetrical converging case
fires, a non-converging one does not), plus event-by-event parity with the A-share functions
(pennant_triangle_eval.triangle_one, flag_ascending_triangle_eval.asc_one) on random series when the A-share repo
sits next to this one.

Smoke (--count-only, after registering 2b0f71b; no returns read; parameters unchanged by it)
--------------------------------------------------------------------------------------------
broad_pit 4,437 symbols; signal days 2016-01-04 ~ 2026-10-08 (2,707). Data effectively start 2016-01-04: qlib returns
only the broad_pit membership spans (same loader and limitation as replicate_head_shoulders), so a name that drops
out and comes back has its sessions joined across the gap.
    ST symmetrical   4,425 events (2,371 symbols), valid quarters 42/44, S&P 500 (today's list) 548   (A-shares S1: 7,145)
    AT ascending     4,293 events (2,312 symbols), 42/43, S&P 500 806                                (A-shares S1: 5,291)
    AT with an ST event within 20 sessions: 472 (11%; A-shares S1 11%)
Per year ST 171 (2016) ~ 590 (2021), AT 241 (2016) ~ 537 (2024). All four items have >= 8 valid quarters.

Result (2026-11-22; registered 2b0f71b, smoke 1036e11; 200 common-shift draws; threshold |t| >= 4.16, null median 2.05
-- triangle breakouts bunch in time, so the null is wide)
--------------------------------------------------------------------------------------------------------------
**Neither triangle replicates: both lean negative, but nothing reaches the bar, so by the registered rule the
A-share "triangle breakouts underperform" is A-share-specific.**
    C1 symmetrical H10   -0.0193  t -2.96  71% of 42 quarters  halves -0.0200 / -0.0187   no direction  (A: -6.87 / -6.51)
    C2 symmetrical H20   -0.0198  t -3.05  62% of 42           halves -0.0274 / -0.0123   no direction  (A: -5.48 / -7.86)
    A1 ascending H10     -0.0118  t -1.86  62% of 42           halves -0.0155 / -0.0081   no direction  (A: -5.73 / -5.37)
    A2 ascending H20     -0.0093  t -1.40  64% of 42           halves -0.0214 / +0.0028   no direction  (A: -6.10 / -7.19)
Size: symmetrical about 40% of the A-share effect, ascending about 20%.
Reported only (cannot overturn the above):
- Residual (past 5/20/60-day control): symmetrical -0.0107 (t -1.75) / -0.0100 (t -1.69); ascending -0.0024 (t -0.41)
  / +0.0011 (t +0.19) -- what is left of the ascending lean is the prior run-up.
- Top third by dollar volume: no direction (symmetrical t -0.90 / +0.19, ascending +0.62 / +0.66).
- S&P 500 members (TODAY's list): symmetrical +0.0140 (t +0.80) / +0.0303 (t +1.65); ascending +0.0267 (t +2.27) /
  +0.0336 (t +3.04). Survivorship-exposed (names whose breakouts worked grew into the index) and not evidence, but
  nothing here says large-cap triangle breakouts lag.
Handling (decided in advance): no direction -> A-share-specific; nothing changes in either repo. DSA's US rule keeps
tagging triangles "patterns have no direction".

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_triangles.py --selftest
    .venv/Scripts/python scripts/replicate_triangles.py --count-only
    .venv/Scripts/python scripts/replicate_triangles.py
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

from replicate_head_shoulders import load, pivots  # noqa: E402
from replicate_platform_retest import has_direction, percentiles, stat  # noqa: E402

logger = logging.getLogger("replicate_triangles")

OUTPUT = REPO / "docs" / "replicate_triangles.json"
SIGNAL_START = pd.Timestamp("2016-01-01")
HOLDS = (10, 20)
K = 5
# symmetrical (pennant_triangle_eval)
ST_SPAN_MIN, ST_SPAN_MAX, PRE, PRE_PCT, CONV = 15, 60, 20, 0.10, 0.5
# ascending (flag_ascending_triangle_eval)
AT_SPAN_MIN, AT_SPAN_MAX, FLAT, RISE = 20, 60, 0.02, 0.02
HEIGHT, BRK, LOOKAHEAD = 0.05, 0.02, 20
COOLDOWN, HIST, OVERLAP = 20, 60, 20
MIN_SHIFT, MAX_SHIFT, DRAWS = 130, 600, 200
MIN_THRESHOLD = 1.96
SEED = 20261122
ITEMS = {"C1": ("ST", 10), "C2": ("ST", 20), "A1": ("AT", 10), "A2": ("AT", 20)}
FLAGS = ("ST", "AT")
A_SHARE_SCRIPTS = REPO.parent / "Macd-Qlib-Analyzer" / "scripts"


# ---------------------------------------------------------------- events (mirror of the A-share functions)

def _stack_lows(x: np.ndarray):
    """Yield the last four stack entries each time a low is pushed or replaces the top."""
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
        if t == -1 and len(stack) >= 4:
            yield stack[-4:]


def triangle_one(x: np.ndarray) -> list[int]:
    """Symmetrical-triangle breakouts on one stock's valid sessions, before the cooldown."""
    n = len(x)
    out: list[int] = []
    for (a, _, H1), (b, _, L1), (c, _, H2), (d, _, L2) in _stack_lows(x):
        if not (ST_SPAN_MIN <= d - a <= ST_SPAN_MAX and a >= PRE and H2 < H1 and L2 > L1):
            continue
        if (H1 - L1) / H1 < HEIGHT or x[a] < x[a - PRE] * (1 + PRE_PCT):
            continue
        su, sl = (H2 - H1) / (c - a), (L2 - L1) / (d - b)

        def up(s, H1=H1, su=su, a=a):
            return H1 + su * (s - a)

        def dn(s, L1=L1, sl=sl, b=b):
            return L1 + sl * (s - b)

        w0, w1 = H1 - dn(a), up(d) - L2
        if not (0 < w1 <= CONV * w0):
            continue
        apex = a + w0 / (sl - su)
        c0 = d + K
        for s in range(d + 1, min(c0 + LOOKAHEAD + 1, n)):
            if s > apex or x[s] < dn(s):
                break
            if s >= c0 and x[s] > up(s) * (1 + BRK):
                out.append(s)
                break
    return out


def asc_one(x: np.ndarray) -> list[int]:
    """Ascending-triangle breakouts on one stock's valid sessions, before the cooldown."""
    n = len(x)
    out: list[int] = []
    for (a, _, H1), (b, _, L1), (c, _, H2), (d, _, L2) in _stack_lows(x):
        if not (AT_SPAN_MIN <= d - a <= AT_SPAN_MAX):
            continue
        R = max(H1, H2)
        if min(H1, H2) / R < 1 - FLAT or L2 < L1 * (1 + RISE) or (H1 - L1) / H1 < HEIGHT:
            continue
        sl = (L2 - L1) / (d - b)
        apex = b + (R - L1) / sl
        c0 = d + K
        for s in range(d + 1, min(c0 + LOOKAHEAD + 1, n)):
            if s > apex or x[s] < L1 + sl * (s - b):
                break
            if s >= c0 and x[s] > R * (1 + BRK):
                out.append(s)
                break
    return out


def events(w: dict) -> dict[str, np.ndarray]:
    c = w["close"]
    cn = c.to_numpy()
    hist = c.shift(HIST).notna().to_numpy()
    out = {f: np.zeros(cn.shape, dtype=bool) for f in FLAGS}
    for j in range(cn.shape[1]):
        pos = np.flatnonzero(np.isfinite(cn[:, j]))
        if len(pos) < 60:
            continue
        x = cn[pos, j].astype("float64")
        for f, ix in (("ST", triangle_one(x)), ("AT", asc_one(x))):
            last = -10 ** 9
            for i in sorted(set(ix)):
                if i - last >= COOLDOWN and hist[pos[i], j]:
                    out[f][pos[i], j] = True
                    last = i
    m = w["member"].to_numpy()
    return {k: v & m for k, v in out.items()}


def near(flag: np.ndarray, width: int) -> np.ndarray:
    cs = np.vstack([np.zeros((1, flag.shape[1]), dtype=np.int64), np.cumsum(flag, axis=0, dtype=np.int64)])
    n = flag.shape[0]
    lo = np.clip(np.arange(n) - width, 0, n)
    hi = np.clip(np.arange(n) + width + 1, 0, n)
    return (cs[hi] - cs[lo]) > 0


def permutation(days, ev, pct, rng) -> dict:
    ks = rng.choice(np.r_[np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)], size=DRAWS, replace=False)
    fam = []
    for k in ks:
        rolled = {f: np.roll(ev[f], int(k), axis=0) for f in FLAGS}
        fam.append(max(abs(stat(days, rolled[f], pct[H])["t"]) for f, H in ITEMS.values()))
    fam = np.array([x for x in fam if np.isfinite(x)])
    q = float(np.quantile(fam, 0.975))
    return {"draws": int(len(fam)), "q975": round(q, 2), "median": round(float(np.median(fam)), 2),
            "threshold": round(max(MIN_THRESHOLD, q), 2)}


# ---------------------------------------------------------------- selftest

def _path(knots: list[tuple[int, float]], n: int) -> np.ndarray:
    xs, ys = zip(*knots)
    return np.interp(np.arange(n), xs, ys)


def selftest() -> int:
    # ascending: the A-share hand-built case
    base = [(0, 9.0), (40, 12.0), (52, 10.5), (64, 11.95), (76, 11.2), (86, 12.2), (87, 12.3), (110, 12.5)]
    x = _path(base, 111)
    assert asc_one(x) == [87], asc_one(x)
    lower_h2 = [(0, 9.0), (40, 12.0), (52, 10.5), (64, 11.5), (76, 11.2), (86, 11.8), (90, 12.5), (110, 12.6)]
    assert asc_one(_path(lower_h2, 111)) == [], "H2 well below H1 is not flat-topped"
    flat_l2 = [(0, 9.0), (40, 12.0), (52, 10.5), (64, 11.95), (76, 10.6), (86, 12.2), (87, 12.3), (110, 12.5)]
    assert asc_one(_path(flat_l2, 111)) == [], "lows not rising (rectangle)"
    # symmetrical: the A-share hand-built cases (H1 12.0@40, L1 10.5@52, H2 11.6@64, L2 11.0@76, then a breakout)
    y = _path([(0, 9.0), (20, 10.5), (40, 12.0), (52, 10.5), (64, 11.6), (76, 11.0), (90, 12.4), (110, 13.0)], 111)
    su, c0 = (11.6 - 12.0) / 24, 81
    first = next(s for s in range(c0, len(y)) if y[s] > (12.0 + su * (s - 40)) * 1.02)
    assert triangle_one(y) == [first], (triangle_one(y), first)
    # a close below the lower line after L2 cancels it (the later low 10.4 < L1 forms no new triangle)
    z = _path([(0, 9.0), (20, 10.5), (40, 12.0), (52, 10.5), (64, 11.6), (76, 11.0), (79, 11.3), (86, 10.4),
               (102, 12.8)], 103)
    assert triangle_one(z) == [], triangle_one(z)
    msg = f"hand-built cases ok (ascending 87, symmetrical {first})"

    if (A_SHARE_SCRIPTS / "flag_ascending_triangle_eval.py").exists():
        sys.path.insert(0, str(A_SHARE_SCRIPTS))
        import flag_ascending_triangle_eval as fa
        import pennant_triangle_eval as pt

        rng = np.random.default_rng(7)
        n_ev, n_diff = {"ST": 0, "AT": 0}, 0
        for _ in range(400):
            drift = rng.normal(0.0005, 0.001)
            x = 20 * np.exp(np.cumsum(rng.normal(drift, 0.02, 600)))
            for f, mine, theirs in (("ST", triangle_one(x), pt.triangle_one(x)), ("AT", asc_one(x), fa.asc_one(x))):
                n_ev[f] += len(theirs)
                n_diff += int(mine != theirs)
        assert n_diff == 0, f"{n_diff} series differ from the A-share functions"
        assert min(n_ev.values()) >= 20, n_ev
        msg += f"; parity with the A-share functions on 400 random series: ST {n_ev['ST']} / AT {n_ev['AT']} events, 0 differ"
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
    overlap = int((ev["AT"] & near(ev["ST"], OVERLAP)).sum())
    sp = np.broadcast_to(w["sp500"], ev["ST"].shape)

    if args.count_only:
        print(f"broad_pit {w['close'].shape[1]} symbols; signal days {days[0].date()} ~ {days[-1].date()} ({len(days)})")
        for k in FLAGS:
            e = pd.Series(ev[k].sum(axis=1), index=days)
            q = e[e > 0].groupby(e[e > 0].index.to_period("Q")).size()
            print(f"  {k}: {int(e.sum())} events ({int(ev[k].any(axis=0).sum())} symbols), valid quarters "
                  f"{int((q >= 5).sum())}/{len(q)}, S&P 500 (today's list) {int((ev[k] & sp).sum())}; by year "
                  f"{dict((str(y), int(v)) for y, v in e.groupby(e.index.year).sum().items())}")
        print(f"  AT with an ST event within {OVERLAP} sessions: {overlap}")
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
    listed = {}
    for f in FLAGS:
        for H in HOLDS:
            listed[f"resid_{f}_H{H}"] = stat(days, ev[f], res[H])
            listed[f"top_third_dollar_volume_{f}_H{H}"] = stat(days, ev[f] & big, pct[H])
            listed[f"sp500_today_{f}_H{H}"] = stat(days, ev[f] & sp, pct[H])

    def verdict(keys) -> str:
        if any(items[k]["replicates"] for k in keys):
            return "replicates (underperforms in both markets)"
        if any(items[k]["has_direction"] for k in keys):
            return "direction but positive (opposite to A-shares)"
        return "no direction (A-share-specific)"

    verdicts = {"symmetrical": verdict(("C1", "C2")), "ascending": verdict(("A1", "A2"))}
    OUTPUT.write_text(json.dumps({"null": null, "items": items, "listed": listed, "verdict": verdicts,
                                  "events": {k: int(v.sum()) for k, v in ev.items()}, "overlap_AT_near_ST": overlap},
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
