r"""Replicating the A-share "user W bottom" test on US stocks: after the close first clears the neckline (the first
rebound high after the first bottom), do W bottoms underperform here too? Plus the MACD-histogram-divergence subset.

Why test this
-------------
2026-11-21 in the A-share repo (Macd-Qlib-Analyzer, scripts/user_w_bottom_eval.py, ledger user-w-bottom). The user
questioned the earlier double-bottom result (double-top-bottom: neckline = highest close between the bottoms, break
2% above it after a 5-session confirmation -> bottoms underperformed). Checking the sampled events against the
user's own charts showed the user draws a different W: the neckline is the FIRST rebound high after the first bottom
(a later, higher spike between the bottoms does not count), and the first close above it after the second bottom
is the breakout -- 2 ~ 15 sessions earlier than the old definition. The rules below were confirmed with the user one
by one on charts (only pattern points and event counts were looked at while defining). A-share result, family of 4,
two-sided, both samples needed:
                            S2 2007~2016 (threshold 2.81)     S1 2017~2026 (threshold 2.75)
    W1 all, H10             -0.0276 t -3.08                   -0.0265 t -4.50     -> holds (underperforms)
    W2 all, H20             -0.0257 t -2.58                   -0.0353 t -4.72     -> no (S2 below the bar)
    D1 hist divergence H10  -0.0231 t -2.48                   -0.0250 t -3.42     -> no
    D2 hist divergence H20  -0.0213 t -2.00                   -0.0346 t -3.74     -> no
(within-day percentile of the holding return minus 0.5.) Reported only there: the residual after the past
5/20/60-day return is about half the raw value and below the bar; W bottoms without divergence lag too; the
divergence subset is ~76% of all W events, so it barely differs from the whole.
The A-share pre-registered handling says: an item holds -> replicate on US stocks. The user asked for it 2026-11-21.
ledger check here: pattern-detectors-us (29 detector patterns incl. double bottom, no direction); head-shoulders-
bottom-us (replicates, underperforms); no W-bottom test with this neckline rule.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above and the A-share double-top-bottom / head-shoulders results.
- This repo: head-and-shoulders bottoms replicate (underperform, small/mid caps); short-term reversal on broad is
  about a third of the A-share size and absent on the S&P 500 (reversal-us-broad); MACD bottom divergence has no
  edge on the S&P 500 (macd-buy-trigger-us, DIF-based).
- No US W-bottom return of any kind was computed before this was committed. Event counts (--count-only) below.

Definitions (the A-share ones unchanged; differences marked *)
----------------------------------------------------------------
Each stock is walked over its own valid sessions; "session i" counts those. All on adjusted closes.
    Universe  * broad_pit point-in-time members (monthly top 3000 by dollar volume, price >= $5; survivors only).
    Data      * qlib us_data from 2015-01-02; sessions need close and open present and volume > 0.
    Pivots      close is the max (min) of closes [i-3, i+3], window not flat.
    Bottom 1    a +-3 low pivot B1 that is the lowest close of the previous 20 sessions and at least 8% below the
                highest close of the previous 60 sessions.
    Neckline    N = the close of the first +-3 high pivot after B1; N >= B1 x 1.05; no close between B1 and N below
                B1 x 0.985.
    Bottom 2    B2 = the lowest close after N, up to the current session, among closes <= N; |B2 / B1 - 1| <= 1.5%;
                B2 - B1 in [5, 60] sessions; (N - B1) and (B2 - N) in sessions: the longer <= 2 x the shorter.
    Event       the first session s after N with close > N, the current B2 qualifying, s >= N + 3 (N confirmed) and
                s - B2 <= min(20, B2 - B1). A close above N while B2 does not yet qualify is skipped (keep
                waiting); any close < B1 x 0.985 cancels this B1. Only data up to s is used.
                20-session cooldown per stock; the close 60 sessions earlier must exist.
    Event day * must be a broad_pit member day.
    Divergence  MACD(12, 26, 9) on adjusted close, histogram = 2 x (DIF - DEA). h1 = min histogram over B1 +- 3,
                h2 = min over [B2 - 3, min(B2 + 3, s)]; divergence if h1 < 0 and h2 >= 0.6 x h1. WD = with, WN = without.
    Return    * close[s+H] / open[s+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic   percentile of the return among broad_pit members that day, minus 0.5; mean over the day's events ->
                quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; the A-share test used two separate samples).
    Threshold   W and WD flags shifted by one common k (circular over the signal period), |k| in [130, 600]
                sessions, 200 draws; 97.5th percentile of the per-draw max |t| over the four items, floored at 1.96.

Pre-registered rules (written 2026-11-21, before any US W-bottom return was computed)
------------------------------------------------------------------------------------
Family of 4, two-sided:
    W1  all W, H = 10     W2  all W, H = 20     D1  with divergence, H = 10     D2  with divergence, H = 20
An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of t
    3. both halves' means have the sign of t
    4. >= 8 valid quarters; fewer -> too few to judge
An item "replicates" = it has a direction AND it is negative (the A-share direction for all four).
Read separately for W (W1 or W2) and the divergence subset (D1 or D2).

Reported only
-------------
- Residual (daily cross-sectional OLS over members on the past 5/20/60-day return percentiles and squares), W and WD.
- WN (no divergence) H10 / H20.
- Top third by 20-day mean dollar volume among members that day; S&P 500 members (today's list -- not point-in-time).

Decided in advance
------------------
- W replicates -> "a W-bottom breakout (the user's neckline) is not a buy point" holds in both markets; DSA's US rule
  already tags W bottoms "patterns have no direction" -- the wording could be sharpened (user's call).
- A direction but positive -> the user's W works on US stocks, opposite to A-shares; ledger entry; any use is the
  user's call plus a forward review. Does not reopen the A-share line.
- No direction -> the A-share result is A-share-specific; nothing changes in either repo.
- The divergence subset is read the same way, as a subset of W.

Smoke (--count-only; no returns read)
-------------------------------------
Run 2026-11-21 after registering (7c4a7ee) on a fresh local build of us_data (sp500 + broad + broad_pit, built the
same day; the release-upload and forward-archive steps of rebuild_qlib_data.ps1 were not run). Parameters unchanged.
broad_pit 4,418 symbols; signal days 2016-01-04 ~ 2026-10-22 (2,717).
    W  all              7,235 events (2,968 symbols), 43/43 valid quarters   (A-shares S1: 10,260)
    WD with divergence  5,108 (2,586 symbols), 43/43 -- 71% of W             (A-shares: 76%)
    WN without          2,127 (1,546 symbols), 43/43
    S&P 500 (today's list) W / WD 1,019 / 717
Per year W 269 (2016) ~ 1,136 (2022): thin in 2016 (broad_pit starts 2016-01 and B1 needs 60 sessions of history).

Result (2026-11-21; registered 7c4a7ee; threshold |t| >= 2.81, null median 1.23, 200 draws)
------------------------------------------------------------------------------------------
**W replicates: the user's W-bottom breakout underperforms on US stocks too. The divergence subset replicates at
H10 (D1), not at H20.** All four items negative, as in A-shares.
    W1 all H10          -0.0251  t -3.47  67% of 43 quarters  halves -0.030 / -0.021   REPLICATES   (A: -3.08 / -4.50)
    W2 all H20          -0.0188  t -2.84  72%                 halves -0.018 / -0.020   REPLICATES   (A: -2.58 / -4.72)
    D1 divergence H10   -0.0223  t -2.82  67%                 halves -0.033 / -0.013   REPLICATES   (A: -2.48 / -3.42)
    D2 divergence H20   -0.0109  t -1.72  67%                 halves -0.016 / -0.006   no direction (A: -2.00 / -3.74)
(W2 and D1 clear the bar by 0.03 and 0.01.) Reported only:
- Residual (past 5/20/60-day control): W -0.0184 (t -2.78) / -0.0099 (t -1.62); WD -0.0170 (t -2.25) / -0.0038 (t -0.66).
  At H10 most of the lag survives the control here (A-shares: about half).
- WN (no divergence): -0.0256 (t -2.88) / -0.0298 (t -3.15) -- at least as bad as WD; divergence does not rescue it.
- Top third by dollar volume: no direction (t -0.62 / -0.28) -- the lag is a small/mid-cap effect, as with H&S bottoms.
- S&P 500 (TODAY's list): +0.0143 (t +1.30) / +0.0232 (t +2.01). Survivorship-exposed; not evidence, but nothing
  here says the lag reaches large caps.
Handling (decided in advance): W replicates -> "a W-bottom breakout (the user's neckline) is not a buy point" holds
in both markets, for small/mid caps; DSA's US rule already tags W bottoms "patterns have no direction" -- sharpening
the wording is the user's call.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_user_w_bottom.py --selftest
    .venv/Scripts/python scripts/replicate_user_w_bottom.py --count-only
    .venv/Scripts/python scripts/replicate_user_w_bottom.py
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

logger = logging.getLogger("replicate_user_w_bottom")

OUTPUT = REPO / "docs" / "replicate_user_w_bottom.json"
SIGNAL_START = pd.Timestamp("2016-01-01")
HOLDS = (10, 20)
W = 3
TOL = 0.015
MIN_RISE = 0.05
LOW_DAYS = 20
PRIOR_DAYS, PRIOR_DROP = 60, 0.08
GAP_MIN, GAP_MAX, AFTER = 5, 60, 20
SYM = 2.0
DIV_KEEP = 0.6
COOLDOWN, HIST = 20, 60
MIN_SHIFT, MAX_SHIFT, DRAWS = 130, 600, 200
MIN_THRESHOLD = 1.96
SEED = 20261121
ITEMS = {"W1": ("W", 10), "W2": ("W", 20), "D1": ("WD", 10), "D2": ("WD", 20)}
FLAGS = ("W", "WD", "WN")


# ---------------------------------------------------------------- events (mirror of user_w_bottom_eval)

def pivots(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(x) < 2 * W + 1:
        return np.array([], int), np.array([], int)
    v = sliding_window_view(x, 2 * W + 1)
    flat = v.max(axis=1) == v.min(axis=1)
    hi = np.flatnonzero((v.argmax(axis=1) == W) & ~flat) + W
    lo = np.flatnonzero((v.argmin(axis=1) == W) & ~flat) + W
    return hi, lo


def macd_hist(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x)
    dif = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    dea = dif.ewm(span=9, adjust=False).mean()
    return (2 * (dif - dea)).to_numpy()


def events_one(x: np.ndarray) -> list[tuple[int, int, int, int]]:
    hi, lo = pivots(x)
    out = []
    for b1 in lo:
        nn = hi[hi > b1]
        if not len(nn):
            continue
        n = int(nn[0])
        N, B1 = x[n], x[b1]
        if N < B1 * (1 + MIN_RISE):
            continue
        if b1 < PRIOR_DAYS or B1 > x[b1 - PRIOR_DAYS:b1].max() * (1 - PRIOR_DROP):
            continue
        if B1 >= x[b1 - LOW_DAYS:b1].min():
            continue
        if x[b1:n + 1].min() < B1 * (1 - TOL):
            continue
        b2 = None
        for s in range(n + 1, min(len(x), b1 + GAP_MAX + AFTER + 1)):
            if x[s] < B1 * (1 - TOL):
                break
            if x[s] <= N and (b2 is None or x[s] < x[b2]):
                b2 = s
            if x[s] > N and b2 is not None and s >= n + W:
                left, right = n - b1, b2 - n
                if (abs(x[b2] / B1 - 1) <= TOL and GAP_MIN <= b2 - b1 <= GAP_MAX and s - b2 <= min(AFTER, b2 - b1)
                        and max(left, right) <= SYM * min(left, right)):
                    out.append((s, int(b1), n, b2))
                    break
    return out


def divergence(h: np.ndarray, s: int, b1: int, b2: int) -> bool:
    h1 = np.nanmin(h[max(b1 - W, 0):b1 + W + 1])
    h2 = np.nanmin(h[max(b2 - W, 0):min(b2 + W, s) + 1])
    return bool(h1 < 0 and h2 >= DIV_KEEP * h1)


def events(w: dict) -> dict[str, np.ndarray]:
    cn = w["close"].to_numpy()
    hist = w["close"].shift(HIST).notna().to_numpy()
    out = {f: np.zeros(cn.shape, dtype=bool) for f in FLAGS}
    for j in range(cn.shape[1]):
        pos = np.flatnonzero(np.isfinite(cn[:, j]))
        if len(pos) < PRIOR_DAYS + 2 * W + 2:
            continue
        x = cn[pos, j].astype("float64")
        h = macd_hist(x)
        last = -10 ** 9
        for s, b1, n, b2 in sorted(events_one(x)):
            if s - last < COOLDOWN or not hist[pos[s], j]:
                continue
            last = s
            out["W"][pos[s], j] = True
            out["WD" if divergence(h, s, b1, b2) else "WN"][pos[s], j] = True
    m = w["member"].to_numpy()
    return {k: v & m for k, v in out.items()}


def permutation(days, ev, pct, rng) -> dict:
    from replicate_platform_retest import stat
    ks = rng.choice(np.r_[np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)], size=DRAWS, replace=False)
    fam = []
    for k in ks:
        rolled = {f: np.roll(ev[f], int(k), axis=0) for f in ("W", "WD")}
        fam.append(max(abs(stat(days, rolled[f], pct[H])["t"]) for f, H in ITEMS.values()))
    fam = np.array([x for x in fam if np.isfinite(x)])
    q = float(np.quantile(fam, 0.975))
    return {"draws": int(len(fam)), "q975": round(q, 2), "median": round(float(np.median(fam)), 2),
            "threshold": round(max(MIN_THRESHOLD, q), 2)}


def selftest() -> int:
    """Same constructed series as the A-share script (no qlib needed)."""
    def path(knots):
        xs, ys = zip(*knots)
        return np.interp(np.arange(xs[-1] + 1), xs, ys)

    base = path([(0, 14.0), (70, 11.30), (76, 12.04), (80, 11.60), (83, 12.65), (88, 11.42), (91, 12.18), (120, 13.0)])
    assert events_one(base) == [(91, 70, 76, 88)], events_one(base)
    for knots in ([(0, 14.0), (70, 11.30), (76, 11.68), (82, 11.32), (85, 11.80), (110, 12.5)],
                  [(0, 14.0), (70, 11.30), (76, 12.04), (82, 11.07), (85, 12.20), (110, 12.5)],
                  [(0, 14.0), (70, 11.30), (75, 12.04), (80, 11.32), (95, 12.10), (110, 12.5)],
                  [(0, 14.0), (70, 11.30), (76, 12.04), (84, 11.70), (87, 11.95), (92, 11.40), (95, 12.18), (120, 13.0)]):
        assert events_one(path(knots)) == [], knots
    sharp = path([(0, 14.0), (55, 13.6), (70, 11.30), (76, 12.04), (88, 11.42), (91, 12.18), (120, 13.0)])
    assert events_one(sharp) == [(91, 70, 76, 88)] and divergence(macd_hist(sharp), 91, 70, 88)
    print("selftest ok: same events as the A-share script on the constructed series")
    return 0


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

    from replicate_head_shoulders import load
    from replicate_platform_retest import has_direction, percentiles, stat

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
        print(f"  S&P 500 (today's list) W / WD events: {int(ev['W'][:, w['sp500']].sum())} / "
              f"{int(ev['WD'][:, w['sp500']].sum())}")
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
    sp = np.broadcast_to(w["sp500"], ev["W"].shape)
    listed = {}
    for H in HOLDS:
        for f in ("W", "WD"):
            listed[f"resid_{f}_H{H}"] = stat(days, ev[f], res[H])
        listed[f"WN_H{H}"] = stat(days, ev["WN"], pct[H])
        listed[f"top_third_dollar_volume_W_H{H}"] = stat(days, ev["W"] & big, pct[H])
        listed[f"sp500_today_W_H{H}"] = stat(days, ev["W"] & sp, pct[H])

    def verdict(keys) -> str:
        if any(items[k]["replicates"] for k in keys):
            return "replicates (underperforms in both markets)"
        if any(items[k]["has_direction"] for k in keys):
            return "direction but positive (opposite to A-shares)"
        return "no direction (A-share-specific)"

    verdicts = {"W": verdict(("W1", "W2")), "divergence_subset": verdict(("D1", "D2"))}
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
