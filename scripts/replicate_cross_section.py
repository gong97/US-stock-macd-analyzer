r"""Replicating two A-share findings on US stocks: short-term reversal and "high-level overheating".

Why test this
-------------
The A-share repo (Macd-Qlib-Analyzer) found that nearly every signal that "looked bullish" -- chart
patterns, main-force capital inflow, continuation gaps -- was followed by UNDERperformance, and traced
all of them to one effect: A-share short-term reversal. The positive control there
(scripts/reversal_flow_robustness.py, 2026-10-04):

    top 20% by 5-day return -> 10-day within-day percentile
        2020~2026  -0.0289  t +8.99 (underperform direction)  25/27 quarters
        2011~2019  -0.0316  t +9.14                           34/36 quarters
        large caps (top third by 20-day turnover)  t +5.62
    bottom 20% by 5-day return: no rebound (t +0.38 / +2.68 in the underperform direction)

and "high-level overheating" (scripts/turning_point_confirm.py there, confirmed 2023~2026):

    A  in the high zone (close >= 95% of the 60-day max close) and close > MA20 by 11.14%   t -6.24
    B  in the high zone, turnover > 2.953x its own 120-day median and the day up > 3.3797%   t -6.60

The user asked whether these are A-share-specific (retail-driven market) or general. US literature
has short-term reversal too (Jegadeesh 1990, Lehmann 1990), concentrated in small caps and weaker in
recent decades. This tests the A-share rules unchanged on US data.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All the A-share numbers above, and that repo's whole ledger.
- This repo's ledger, especially skill_eval (scripts/skill_eval.py): no bonus flag effective on the
  S&P 500; skill4 (RV > 4, change > 5%, near the 60-day high) effective t 1.94 -- skill4 is a cousin
  of overheat rule B, so B is expected to lean negative.
- Data shape only: qlib us_data 2015-01-02 ~ 2026-10-02; instruments broad 3000, sp500 503; **no
  instrument in broad ends before 2026-09** (survivors only); fields open/close/high/low/volume/factor,
  no turnover. SPY / QQQ / IWM exist as features.
- No US return of any kind was computed for these groups before this was committed.

Definitions
-----------
    Universes  broad (3000, the model universe -- closest to the A-share random sample, all caps)
               and sp500 (503, large caps). qlib us_data, yfinance-adjusted. **Survivorship-biased**:
               today's names projected back. Statistics are relative to the same day's survivors.
               The bias matters most for the LOSER side (stocks that kept falling until delisted are
               missing), so the loser result is reported, not judged.
    Signal     2016-01-01 onward (60/120-bar warm-up), through the last day with a full label.
    Return     close[t+10] / open[t+1] - 1; |r| > 200% dropped -- as scripts/skill_eval.py.
    Statistic  within-day percentile of the 10-day return among the same universe, minus 0.5;
               mean over the day's events -> mean over event days per quarter (< 5 days dropped) ->
               t across quarters. Halves 2016Q1~2021Q2 / 2021Q3~ (this repo's split).
    Groups     REV   top 20% by 5-day return close[t]/close[t-5]-1, ranked within the universe that day
               LOSER bottom 20% by the same (reported only)
               OH_A  high zone and close/MA20 - 1 > 0.1114
               OH_B  high zone and volume / median(volume over the previous 120 sessions, >= 60)
                     > 2.953 and the day's change > 3.3797%  (volume in place of turnover: equal when
                     the share count is unchanged; same substitution as this repo's skill3/4)
               Thresholds are the A-share ones, unchanged -- this is a replication, not a refit.

Pre-registered criteria (written 2026-10-04, before any US return was computed for these groups)
------------------------------------------------------------------------------------------------
Two families, direction "underperform" (directional t = -t):
    reversal  R1 REV on broad, R2 REV on sp500
    overheat  O1 OH_A on broad, O2 OH_B on broad
An item holds when all three hold:
    1. directional t >= its family's permutation threshold (each stock's flags shifted circularly within
       its own date range by k from +/-[30, 600], 200 draws, per draw the family max, 97.5th percentile)
    2. >= 60% of quarters underperform
    3. both halves' means negative

Reported, not used to decide
----------------------------
- LOSER on broad and sp500 (does the loser side rebound? survivorship pushes it towards "yes")
- OH_A / OH_B on sp500; event counts; mean-relative excess return
- A side-by-side table with the A-share numbers

Decided in advance
------------------
- R1 holds -> short-term reversal is not A-share-specific; record the US magnitude next to the A-share one.
- R1 fails -> on US stocks it is weak or absent at this horizon: the A-share "bullish signals underperform"
  pattern is (at least much more) A-share-specific.
- R2 answers the same for large caps (the A-share large-cap result was t 5.62).
- O1/O2 likewise for overheating.
- Nothing changes in this repo's report without the user. If R2 holds, propose a "don't chase" note like
  the A-share report's (A-share commit 0c9eebe); if it fails, say so.

Results (2026-10-04, broad 3000 / sp500 501 symbols, signals 2016-01 ~ 2026-09, 200 draws)
---------------------------------------------------------------------------------------
dir t = t in the underperform direction; mean / halves are within-day percentile minus 0.5.

    item              mean     dir t  thresh  under  halves              verdict | A-share
    R1 REV broad     -0.0089   4.65   2.49    72%   -0.0117 / -0.0059   HOLDS   | -0.029, t 8.99 / 9.14
    R2 REV sp500     -0.0021   0.93   2.49    60%   -0.0052 / +0.0011   fails   | large caps t 5.62
    O1 OH_A broad    -0.0170   3.77   4.87    72%   -0.0258 / -0.0077   fails   | t 6.24
    O2 OH_B broad    -0.0213   4.62   4.87    79%   -0.0219 / -0.0205   fails   | t 6.60

Reading, as decided in advance:
- **Short-term reversal exists on US stocks, at about a third of the A-share size**, and weaker in the
  second half (-0.0117 -> -0.0059). On the S&P 500 it is absent: large-cap winners do not lag. The
  A-share large-cap result (t 5.62) has no US counterpart -- the "bullish signals underperform" pattern
  is largely an A-share (and US small-cap) phenomenon.
- **Overheating does not clear the bar.** Both rules lean negative in both halves (79% of quarters for
  B), but the threshold is high because the permuted maxima centre at +3.15: names that trip these rules
  underperform on random dates of their own too. Most of what the rules catch is *which* stocks (volatile
  small caps), not *when*. In A-shares the timing itself carried the effect.

Reported only (cannot overturn the above):
- LOSER (bottom 20% by 5-day return): broad +0.0023 (dir t -1.07, no clear effect); **sp500 +0.0094,
  dir t -4.44, 77% of quarters outperform -- large-cap losers rebound**. Survivorship pushes exactly this
  way (losers that kept falling until delisted are missing), so treat it as an upper bound. A-share
  losers did not rebound.
- Mean-relative excess for REV broad is -0.01%, near zero while the percentile is -0.0089: US winners'
  returns are right-skewed (a few keep running), so the typical winner lags but the average does not.
- OH_A / OH_B on the S&P 500: about zero (dir t -0.01 / -0.13).

Usage
-----
    python scripts/replicate_cross_section.py --smoke   # event counts only, no returns
    python scripts/replicate_cross_section.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import (  # noqa: E402
    MAX_SHIFT,
    MIN_QUARTER_SHARE,
    MIN_SHIFT,
    N_PERMUTATIONS,
    QLIB_DATA_DIR,
    SIGNIFICANCE,
    daily_event_mean,
    directional_t,
    forward_returns,
    quarter_stats,
)

OUTPUT = REPO / "docs" / "replicate_cross_section.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
TAIL = 0.2
ZONE_WINDOW, ZONE_RATIO = 60, 0.95
DIST_MA20 = 0.1114
HEAT_WINDOW, HEAT_MULT, HEAT_PCT = 120, 2.953, 3.3797
SEED = 20261004
FAMILIES = {
    "reversal": {"R1_REV_broad": ("broad", "REV"), "R2_REV_sp500": ("sp500", "REV")},
    "overheat": {"O1_OH_A_broad": ("broad", "OH_A"), "O2_OH_B_broad": ("broad", "OH_B")},
}
REPORTED = {"L1_LOSER_broad": ("broad", "LOSER"), "L2_LOSER_sp500": ("sp500", "LOSER"),
            "O3_OH_A_sp500": ("sp500", "OH_A"), "O4_OH_B_sp500": ("sp500", "OH_B")}
ASHARE = {"R1_REV_broad": "t +8.99 (2020~26) / +9.14 (2011~19)", "R2_REV_sp500": "large caps t +5.62",
          "O1_OH_A_broad": "t 6.24", "O2_OH_B_broad": "t 6.60",
          "L1_LOSER_broad": "+0.38 / +2.68 (no rebound)"}


def load(universe: str) -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(D.instruments(universe), ["$open", "$close", "$volume"], start_time=DATA_START)
    frame.columns = ["open", "close", "volume"]
    out = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["close", "open"])
        if len(sub) > 200:
            out[str(symbol)] = sub
    return out


def wide(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = pd.DataFrame({s: p["close"] for s, p in prices.items()}).sort_index()
    volume = pd.DataFrame({s: p["volume"] for s, p in prices.items()}).reindex(close.index)
    p5 = close / close.shift(5) - 1
    high_zone = close >= close.rolling(ZONE_WINDOW, min_periods=ZONE_WINDOW).max() * ZONE_RATIO
    dist = close / close.rolling(20, min_periods=20).mean() - 1
    normal = volume.shift(1).rolling(HEAT_WINDOW, min_periods=HEAT_WINDOW // 2).median()
    heat = volume / normal.where(normal > 0)
    pct = (close / close.shift(1) - 1) * 100
    rank5 = p5.rank(axis=1, pct=True)
    flags = {
        "REV": (rank5 >= 1 - TAIL),
        "LOSER": (rank5 <= TAIL),
        "OH_A": high_zone & (dist > DIST_MA20),
        "OH_B": high_zone & (heat > HEAT_MULT) & (pct > HEAT_PCT),
    }
    ret = forward_returns(prices).reindex(close.index)
    pctile = ret.rank(axis=1, pct=True) - 0.5
    keep = close.index >= SIGNAL_START
    out = {k: v.loc[keep].fillna(False).to_numpy(bool) for k, v in flags.items()}
    out["pct"] = pctile.loc[keep].to_numpy(float)
    out["excess"] = (ret.sub(ret.mean(axis=1), axis=0)).loc[keep].to_numpy(float)
    out["dates"] = close.index[keep]
    valid = close.loc[keep].notna().to_numpy()
    spans = []
    for j in range(valid.shape[1]):
        idx = np.flatnonzero(valid[:, j])
        spans.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0))
    out["spans"] = spans
    return out


def item_stats(data: dict, flag: str) -> dict:
    daily = pd.Series(daily_event_mean(data["pct"], data[flag]), index=data["dates"])
    s = quarter_stats(daily, -1)
    ex = pd.Series(daily_event_mean(data["excess"], data[flag]), index=data["dates"])
    s["mean_excess"] = float(ex.mean())
    s["events"] = int(data[flag].sum())
    return s


def holds(s: dict, threshold: float) -> bool:
    return bool(s.get("directional_t") is not None and s["directional_t"] >= threshold
                and s["share_in_direction"] >= MIN_QUARTER_SHARE
                and s["first_half_mean"] < 0 and s["second_half_mean"] < 0)


def shifted(flag: np.ndarray, spans: list[tuple[int, int]], rng) -> np.ndarray:
    out = np.zeros_like(flag)
    for j, (lo, hi) in enumerate(spans):
        length = hi - lo
        if length <= 2 * MIN_SHIFT:
            continue
        if length <= 2 * MAX_SHIFT:
            k = int(rng.integers(MIN_SHIFT, length - MIN_SHIFT))
        else:
            k = int(rng.integers(MIN_SHIFT, MAX_SHIFT + 1)) * (1 if rng.random() < 0.5 else -1)
        out[lo:hi, j] = np.roll(flag[lo:hi, j], k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    t0 = time.time()
    data = {u: wide(load(u)) for u in ("broad", "sp500")}
    print(f"loaded in {time.time() - t0:.0f}s: " + ", ".join(
        f"{u} {d['pct'].shape[1]} symbols x {d['pct'].shape[0]} days" for u, d in data.items()), flush=True)

    if args.smoke:
        for u, d in data.items():
            print(u, {f: int(d[f].sum()) for f in ("REV", "LOSER", "OH_A", "OH_B")})
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    quarters = {u: d["dates"].to_period("Q") for u, d in data.items()}
    result = {"families": {}, "reported": {}}
    rng = np.random.default_rng(SEED)
    for fam, members in FAMILIES.items():
        observed = {name: item_stats(data[u], f) for name, (u, f) in members.items()}
        null = []
        for _ in range(N_PERMUTATIONS):
            best = -np.inf
            for name, (u, f) in members.items():
                d = data[u]
                sh = shifted(d[f], d["spans"], rng)
                best = max(best, directional_t(daily_event_mean(d["pct"], sh), quarters[u].to_numpy(), -1))
            null.append(best)
        finite = [x for x in null if np.isfinite(x)]
        threshold = float(np.quantile(finite, 1 - SIGNIFICANCE))
        for name, s in observed.items():
            s["holds"] = holds(s, threshold)
        result["families"][fam] = {"threshold": threshold, "null_median": float(np.median(finite)),
                                   "items": observed}
    for name, (u, f) in REPORTED.items():
        result["reported"][name] = item_stats(data[u], f)
    OUTPUT.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")

    def line(name, s, verdict=""):
        dt = s.get("directional_t")
        return (f"  {name:16s} mean {s.get('mean', float('nan')):+.4f}  dir t {dt if dt is None else round(dt, 2)!s:>6}  "
                f"under {s.get('share_in_direction', float('nan')):.0%}  halves {s.get('first_half_mean', float('nan')):+.4f} / "
                f"{s.get('second_half_mean', float('nan')):+.4f}  excess {s['mean_excess']:+.2%}  events {s['events']}  "
                f"{verdict}  | A-share: {ASHARE.get(name, '-')}")

    for fam, r in result["families"].items():
        print(f"\n[{fam}] threshold {r['threshold']:+.2f} (null median {r['null_median']:+.2f})")
        for name, s in r["items"].items():
            print(line(name, s, "HOLDS" if s["holds"] else "fails"))
    print("\n[reported only]")
    for name, s in result["reported"].items():
        print(line(name, s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
