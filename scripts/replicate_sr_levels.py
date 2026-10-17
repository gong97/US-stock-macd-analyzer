r"""Replicating the A-share support / resistance test on US stocks: do common level methods make price turn
more often than random levels at the same distance?

Why test this
-------------
2026-10-16 in the A-share repo (Macd-Qlib-Analyzer, scripts/sr_levels_reaction.py) the user wanted the daily
report to show support and resistance and doubted the existing method. The test measured price REACTION,
not returns: after price touches a level, does it reverse by 1 ATR within 5 sessions before breaking through
by 0.5 ATR, compared with three random levels of the same stock at the same ATR distance?
A-share result (2019~2026, 297 stocks, 701k events): none of 16 items (8 sources x support / resistance)
reached the explore gate (uplift >= 3 points and t >= 1.96); best +1.3 points (t 1.09); 52-week highs/lows
and unfilled gaps reversed LESS often than random levels (were broken more often). The daily report there
dropped support / resistance and now shows a +/-1 ATR next-day range instead.
The user asked (2026-10-17) to carry the A-share work to the US repo and re-prove what needs proving.
ledger check support / resistance: none. New object for this repo.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above; this repo's replicate_gap_fill.py design (its results were not available
  when this was committed).
- No US level-reaction number had been computed. The --count-only smoke (event counts) is recorded below.

Definitions (differences from the A-share script are marked *)
--------------------------------------------------------------
    Sample    * the same 300 broad_pit members as replicate_gap_fill.py (seed 20261017, >= 600 sessions);
                fully adjusted OHLCV.
    Signals     every 5th session per stock from the 250th session and from 2016-01-01; ATR = 20-session
                mean true range at the signal day.
    Sources     at the signal day, the nearest level above (resistance) and below (support) whose distance is
                0.3 ~ 3 ATR (too-close levels skipped):
                  dsa        DSA's method as coded: resistance = 20-session high incl. today if above close;
                             support = MA5 (close 0~2% above it) -> MA10 (same) -> MA20 (close >= MA20)
                  swing      confirmed pivot highs and lows of the last 120 sessions (5 bars each side)
                  volume     peaks of the last 120 sessions' volume-at-price (each day's volume spread evenly over
                             [low, high] in 0.5% bins; local max within +/-3 bins and >= 1.5 x the mean)
                  ma_long    MA60 / MA120 / MA250
                  week52     250-session high / low
                  gap        unfilled gaps >= 2% from the last 120 sessions (down-gap upper edge, up-gap lower edge)
                  confluence levels from swing / volume / ma_long / week52 / gap where >= 2 sources sit within 1%
              * round numbers are NOT tested: this data has adjusted prices only (no unadjusted series), so
                round levels cannot be placed. Reported as "not testable".
    Touch       within 10 sessions after the signal, high >= level x (1 - 0.3%) (support: low <= level x 1.003).
    Reaction    resistance: the touch day's high >= level + 0.5 ATR counts as a break; else over the next 5
                sessions, low <= level - 1 ATR first = reversal, high >= level + 0.5 ATR first = break, both on
                one day = break, neither = no reversal. Support mirrored.
    Control     3 pseudo levels per real event: another signal day of the same stock (>= 20 sessions away),
                same ATR distance and side.
    Statistic   per quarter (real event's signal day): real reversal rate among touched minus pseudo reversal
                rate among touched; t across quarters; uplift = whole-sample rate difference.
                Valid quarter = >= 20 touched real and pseudo events. Halves split at 2021-07-01.

Pre-registered rules (written 2026-10-17, before any US level-reaction number was computed)
--------------------------------------------------------------------------------------------
Family of 14: 7 sources x {resistance, support}. Holm, one-sided alpha 0.025, ordered by t; an item holds if:
    1. t >= its Holm threshold (first failure stops the sequence)
    2. uplift >= 3 percentage points
    3. both halves' mean quarterly difference > 0
    4. >= 8 valid quarters

Reported only
-------------
- Touch rates, reversal rates real vs pseudo, mean distance in ATR, event counts per item.

Decided in advance
------------------
- Nothing holds -> the A-share conclusion replicates: these methods are no better than random levels on US
  daily data either; the US report keeps showing no support / resistance; line closed in both markets.
- An item holds -> ledger entry; whether the US report shows that source's nearest levels (with its
  historical reversal rate vs random) is the user's call, plus a forward review. It does not reopen the
  A-share line.

Smoke (--count-only, run while writing these rules; no reaction outcome read)
-----------------------------------------------------------------------------
300 stocks, 672,519 events (resistance / support): swing 91,705 / 95,392; dsa 68,718 / 39,549;
confluence 60,507 / 60,978; ma_long 47,833 / 54,483; volume 47,762 / 52,054; week52 25,662 / 16,959;
gap 4,981 / 5,936.

Result (2026-10-17; 300 stocks, 672,519 events)
-------------------------------------------------
**Nothing holds. The A-share conclusion replicates: these level methods are no better than random levels on US
daily data; the US report keeps showing no support / resistance; line closed in both markets.**
Reversal within 5 sessions after a touch, real vs random levels (uplift, t, Holm threshold):
    week52 resistance  36.6% vs 34.9%  +1.7  t +2.89 (2.91)   <- closest; also below the 3-point floor
    volume support     36.4% vs 35.6%  +0.8  t +1.42          dsa resistance  34.9% vs 34.7%  +0.2  t +1.39
    dsa support        37.4% vs 36.6%  +0.8  t +1.09          swing support   36.6% vs 36.3%  +0.3  t +0.82
    confluence  R / S  +0.6 / -0.2                            ma_long  R / S  +0.1 / -0.1
    swing resistance   -0.1                                   volume resistance -0.9
    week52 support     31.5% vs 34.5%  -3.0  (broken more often than random, as in A-shares)
    gap        R / S   -1.8 / +0.1
    round numbers      not testable (adjusted prices only)
All 14 differences sit within -3.0 ~ +1.7 points, like the A-share -5.8 ~ +1.3.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_sr_levels.py --count-only
    .venv/Scripts/python scripts/replicate_sr_levels.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import HALF_SPLIT  # noqa: E402

OUTPUT = REPO / "docs" / "replicate_sr_levels.json"
SIGNAL_START = pd.Timestamp("2016-01-01")
SOURCES = ("dsa", "swing", "volume", "ma_long", "week52", "gap", "confluence")
SIDES = ("resistance", "support")
STEP = 5
TOUCH_DAYS, REACT_DAYS = 10, 5
TOUCH_TOL = 0.003
REVERSE_ATR, BREAK_ATR = 1.0, 0.5
MIN_DIST_ATR, MAX_DIST_ATR = 0.3, 3.0
LOOKBACK, PIVOT_K, BIN = 120, 5, 0.005
N_PSEUDO, MIN_GAP_DAYS = 3, 20
UPLIFT_MIN, MIN_TOUCH_PER_Q, MIN_QUARTERS = 0.03, 20, 8
ALPHA = 0.025
SEED = 20261018


# ---------------------------------------------------------------- levels (mirror of the A-share script, no round)

def candidate_levels(t: int, a: dict) -> dict[str, list[float]]:
    h, l, c, v = a["high"], a["low"], a["close"], a["volume"]
    lo = max(0, t - LOOKBACK + 1)
    out: dict[str, list[float]] = {}
    piv = []
    for i in range(lo + PIVOT_K, t - PIVOT_K + 1):
        if h[i] >= h[i - PIVOT_K:i + PIVOT_K + 1].max():
            piv.append(h[i])
        if l[i] <= l[i - PIVOT_K:i + PIVOT_K + 1].min():
            piv.append(l[i])
    out["swing"] = piv
    hh, ll, vv = h[lo:t + 1], l[lo:t + 1], v[lo:t + 1]
    base = ll.min()
    peaks: list[float] = []
    if base > 0 and hh.max() > base:
        nb = int(math.log(hh.max() / base) / math.log(1 + BIN)) + 1
        prof = np.zeros(nb)
        for hi_, lo_, vol in zip(hh, ll, vv):
            i0 = int(math.log(lo_ / base) / math.log(1 + BIN))
            i1 = int(math.log(hi_ / base) / math.log(1 + BIN))
            prof[i0:i1 + 1] += vol / (i1 - i0 + 1)
        mean = prof.mean()
        peaks = [base * (1 + BIN) ** (i + 0.5) for i in range(nb)
                 if prof[i] >= 1.5 * mean and prof[i] == prof[max(0, i - 3):i + 4].max()]
    out["volume"] = peaks
    out["ma_long"] = [x for x in (a["ma60"][t], a["ma120"][t], a["ma250"][t]) if np.isfinite(x)]
    out["week52"] = [x for x in (a["hi250"][t], a["lo250"][t]) if np.isfinite(x)]
    gaps = []
    for g in range(max(1, lo), t + 1):
        if h[g] < l[g - 1] and (l[g - 1] - h[g]) / l[g - 1] >= 0.02:
            top = l[g - 1]
            if g == t or h[g + 1:t + 1].max() < top:
                gaps.append(top)
        if l[g] > h[g - 1] and (l[g] - h[g - 1]) / h[g - 1] >= 0.02:
            bottom = h[g - 1]
            if g == t or l[g + 1:t + 1].min() > bottom:
                gaps.append(bottom)
    out["gap"] = gaps
    tagged = sorted((x, s) for s in ("swing", "volume", "ma_long", "week52", "gap") for x in out[s])
    conf = []
    for x, _ in tagged:
        members = [(y, z) for y, z in tagged if abs(y / x - 1) <= 0.01]
        if len({z for _, z in members}) >= 2:
            conf.append(float(np.mean([y for y, _ in members])))
    out["confluence"] = conf
    ma5, ma10, ma20, ct = a["ma5"][t], a["ma10"][t], a["ma20"][t], c[t]
    sup = None
    for m in (ma5, ma10):
        if np.isfinite(m) and m > 0 and abs(ct - m) / m <= 0.02 and ct >= m:
            sup = m
            break
    if sup is None and np.isfinite(ma20) and ct >= ma20:
        sup = ma20
    r20 = h[max(0, t - 19):t + 1].max()
    out["dsa"] = [x for x in (sup, r20 if r20 > ct else None) if x is not None]
    return out


def pick(levels: list[float], close: float, atr: float, side: str) -> float | None:
    if side == "resistance":
        cand = sorted(x for x in levels if MIN_DIST_ATR * atr <= x - close <= MAX_DIST_ATR * atr)
        return cand[0] if cand else None
    cand = sorted((x for x in levels if MIN_DIST_ATR * atr <= close - x <= MAX_DIST_ATR * atr), reverse=True)
    return cand[0] if cand else None


def react(t: int, level: float, atr: float, side: str, a: dict) -> tuple[bool, int]:
    h, l = a["high"], a["low"]
    n = len(h)
    for tau in range(t + 1, min(t + TOUCH_DAYS, n - 1) + 1):
        touched = h[tau] >= level * (1 - TOUCH_TOL) if side == "resistance" else l[tau] <= level * (1 + TOUCH_TOL)
        if not touched:
            continue
        if (h[tau] >= level + BREAK_ATR * atr) if side == "resistance" else (l[tau] <= level - BREAK_ATR * atr):
            return True, 0
        for j in range(tau + 1, min(tau + REACT_DAYS, n - 1) + 1):
            if side == "resistance":
                rev, brk = l[j] <= level - REVERSE_ATR * atr, h[j] >= level + BREAK_ATR * atr
            else:
                rev, brk = h[j] >= level + REVERSE_ATR * atr, l[j] <= level - BREAK_ATR * atr
            if brk:
                return True, 0
            if rev:
                return True, 1
        return True, 0
    return False, 0


def stock_events(args: tuple[str, pd.DataFrame]) -> list[dict]:
    code, df = args
    a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    c = df["close"]
    for wnd in (5, 10, 20, 60, 120, 250):
        a[f"ma{wnd}"] = c.rolling(wnd).mean().to_numpy()
    a["hi250"] = df["high"].rolling(250).max().to_numpy()
    a["lo250"] = df["low"].rolling(250).min().to_numpy()
    prev_c = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    a["atr"] = tr.rolling(20).mean().to_numpy()
    dates = df.index
    n = len(df)
    last = n - 1 - (TOUCH_DAYS + REACT_DAYS + 1)
    sig = [t for t in range(250, last + 1, STEP)
           if dates[t] >= SIGNAL_START and np.isfinite(a["atr"][t]) and a["atr"][t] > 0]
    if len(sig) < 10:
        return []
    rng = np.random.default_rng(SEED + zlib.crc32(code.encode()) % 10000)
    rows = []
    for t in sig:
        cand = candidate_levels(t, a)
        atr, close = a["atr"][t], a["close"][t]
        for src in SOURCES:
            for side in SIDES:
                lvl = pick(cand[src], close, atr, side)
                if lvl is None:
                    continue
                d_atr = abs(lvl - close) / atr
                touched, rev = react(t, lvl, atr, side, a)
                p_t, p_r = [], []
                pool = [u for u in sig if abs(u - t) >= MIN_GAP_DAYS]
                for u in (rng.choice(pool, size=min(N_PSEUDO, len(pool)), replace=False) if pool else []):
                    plv = a["close"][u] + (d_atr if side == "resistance" else -d_atr) * a["atr"][u]
                    pt, pr = react(int(u), plv, a["atr"][u], side, a)
                    p_t.append(pt)
                    p_r.append(pr)
                rows.append({"code": code, "date": dates[t], "source": src, "side": side, "dist_atr": d_atr,
                             "touched": touched, "rev": rev, "p_n": len(p_t), "p_touched": int(sum(p_t)),
                             "p_rev": int(sum(p_r))})
    return rows


def load_sample() -> list[tuple[str, pd.DataFrame]]:
    from replicate_gap_fill import load, sample_symbols

    w = load()
    out = []
    for sym in sample_symbols(w):
        df = pd.DataFrame({f: w[f][sym] for f in ("open", "high", "low", "close", "volume")})
        df = df.dropna(subset=["open", "high", "low", "close"])
        df = df[df["volume"] > 0]
        if len(df) >= 300:
            out.append((sym, df))
    return out


# ---------------------------------------------------------------- statistics

def summarize(rows: pd.DataFrame, src: str, side: str) -> dict:
    g = rows[(rows["source"] == src) & (rows["side"] == side)].copy()
    if g.empty:
        return {"events": 0, "n_q": 0, "t": float("nan"), "uplift": float("nan")}
    g["q"] = pd.PeriodIndex(g["date"], freq="Q")
    diffs, starts = [], []
    for q, qg in g.groupby("q"):
        rt, pt = qg["touched"].sum(), qg["p_touched"].sum()
        if rt < MIN_TOUCH_PER_Q or pt < MIN_TOUCH_PER_Q:
            continue
        diffs.append(qg["rev"].sum() / rt - qg["p_rev"].sum() / pt)
        starts.append(q.start_time)
    d = pd.Series(diffs, index=starts)
    n = len(d)
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n))) if n >= 3 and d.std(ddof=1) > 0 else float("nan")
    first, second = d[d.index < HALF_SPLIT], d[d.index >= HALF_SPLIT]
    real = g["rev"].sum() / max(g["touched"].sum(), 1)
    pseudo = g["p_rev"].sum() / max(g["p_touched"].sum(), 1)
    return {"events": int(len(g)), "touch_rate": float(g["touched"].mean()),
            "pseudo_touch_rate": float(g["p_touched"].sum() / max(g["p_n"].sum(), 1)),
            "rev_rate": float(real), "pseudo_rev_rate": float(pseudo), "uplift": float(real - pseudo),
            "dist_atr": float(g["dist_atr"].mean()), "n_q": n, "t": t,
            "first": float(first.mean()) if len(first) else float("nan"),
            "second": float(second.mean()) if len(second) else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if OUTPUT.exists() and not args.count_only:
        print(f"{OUTPUT} exists: the verdict is made once. Read the file.")
        return 1
    sample = load_sample()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pd.DataFrame([r for part in pool.map(stock_events, sample, chunksize=4) for r in part])
    if args.count_only:
        print(f"sample {rows['code'].nunique()} stocks, events {len(rows)}")
        print(rows.groupby(["source", "side"]).size().unstack().to_string())
        return 0
    res = {f"{s}/{side}": summarize(rows, s, side) for s in SOURCES for side in SIDES}
    order = sorted(res, key=lambda k: -res[k]["t"] if res[k]["t"] == res[k]["t"] else np.inf)
    m = len(order)
    verdicts, stopped = {}, False
    for i, k in enumerate(order):
        thr = NormalDist().inv_cdf(1 - ALPHA / (m - i))
        s = res[k]
        passed_t = s["t"] == s["t"] and s["t"] >= thr
        ok = (not stopped and passed_t and s["uplift"] >= UPLIFT_MIN and s["first"] > 0 and s["second"] > 0
              and s["n_q"] >= MIN_QUARTERS)
        verdicts[k] = {"holm_threshold": thr, "holds": bool(ok)}
        if not passed_t:
            stopped = True
    OUTPUT.write_text(json.dumps({"results": res, "verdicts": verdicts, "round": "not testable (no unadjusted prices)"},
                                 indent=1, default=float), encoding="utf-8")
    print(f"{'item':22s}{'events':>7s}{'touch':>7s}{'rev':>7s}{'random':>8s}{'uplift':>8s}{'t':>7s}{'q':>4s}  verdict")
    for k in order:
        s = res[k]
        print(f"{k:22s}{s['events']:>7d}{s['touch_rate']:>7.1%}{s['rev_rate']:>7.1%}{s['pseudo_rev_rate']:>8.1%}"
              f"{s['uplift']:>+8.1%}{s['t']:>+7.2f}{s['n_q']:>4d}  "
              f"{'HOLDS' if verdicts[k]['holds'] else 'no'} (Holm {verdicts[k]['holm_threshold']:.2f})")
    print("round numbers: not testable (no unadjusted prices)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
