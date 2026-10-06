r"""MACD bearish divergences, sell triggers and buy triggers on the S&P 500: do they predict 10-day returns?

Why test this / what came before
--------------------------------
The user asked 2026-10-06 to test what the US report shows but nobody had
tested: bearish divergences, the sell triggers that follow them, and the buy
triggers that follow bullish divergences. scripts/skill_eval.py (2026-09-29)
tested only B4, "a bullish divergence in the last 60 bars", on the S&P 500:
t +0.16 on 113,345 events, not effective. The A-share replays found
divergences ineffective too (tech-bonus-family, tech-bonus-near-threshold,
volume-sequence-divergence). The triggers were fixed twice on 2026-10-05/06
(not dated before the divergence is confirmed; a shown buy never rewritten),
so this tests the logic the report runs now.

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- B4 and every other skill_eval result; the A-share results above.
- From the causality work (scripts in the scratchpad, 20 large caps, ~550
  days): 25 bullish divergences, 10 passing the buy prerequisites. No return.
- Nothing about returns after bearish divergences, sell triggers or buy
  triggers on US stocks.

Definitions
-----------
    Universe   sp500 (current constituents), qlib store, yfinance-adjusted,
               survivorship-biased as in skill_eval. Statistics are relative to
               the same day's survivors.
    Replay     Production code only (us_macd_analyzer.compute_indicators on the
               full history; detect_divergences(lookback=60), detect_buy_signal,
               detect_sell_signal on each day's trailing 90 bars), so each day
               sees what the report would have shown.
    Events     H1 bearish divergence   every day a bearish divergence is present
                                       (the report's "Tickers With Divergences")
               H2 sell trigger         the day the report first shows a sell
                                       trigger (any of the six types) not shown
                                       before for that divergence
               H3 buy trigger          the day the report first shows a buy
                                       trigger (ma_cross or candle_break)
               A trigger is identified by (divergence's second extreme date,
               trigger type, trigger date); "first shown" is the first replay
               day it appears.
    Signal     2016-01-01 onward, through the last day with a full label.
    Return     close[t+10] / open[t+1] - 1; |r| > 200% dropped.
    Statistic  as skill_eval: percentile of the 10-day return among all S&P 500
               stocks that day, minus 0.5; mean over the day's events -> mean
               over event days in a quarter (quarters with < 5 event days
               dropped) -> t across quarters.
    Halves     2016Q1-2021Q2 / 2021Q3 onward.
    Directions H1 negative, H2 negative, H3 positive.

Pre-registered criteria (written 2026-10-06, before any return was computed)
----------------------------------------------------------------------------
Family of 3 (H1, H2, H3). An item is effective when all three hold, in its
direction:
    1. directional t >= the family threshold: one common shift k for all
       stocks, each stock's event columns rolled circularly within its own
       date range, |k| drawn from [130, 600] sessions with a random sign
       (130 > 60-bar divergence lookback + up to 60 bars of trigger scan + the
       10-day horizon; a common k keeps events that cluster in time
       together -- docs/research-workflow.md section 4, tools); 200 draws; per
       draw the maximum directional t over the three; threshold = 97.5th
       percentile of those maxima
    2. >= 60% of quarters in the expected direction
    3. both halves' means in the expected direction

Reported, not used to decide
----------------------------
- H2 by trigger type (break_sma5, break_sma10, macd_dead_cross,
  vol_price_bearish, upper_shadow, shrinking_new_high) and H3 by type
  (ma_cross, candle_break), each in its family direction.
- Bearish divergences whose sell prerequisite (RSI >= 65 at the peak, then
  declining) passed vs failed; bullish divergences whose buy prerequisites
  failed.
- Mean-relative and median-relative excess; event counts.

Decided in advance
------------------
- Effective -> recorded confirmed; the report's evidence line says so. The
  signal stays a weak reference, never scored, unless the user decides
  otherwise.
- Not effective -> recorded rejected; the evidence line says "tested on the
  S&P 500, no edge".
- Significantly in the wrong direction (directional t <= -threshold) ->
  propose to the user removing that part from the report.
- Other parameters (lookback, window, trigger rules, horizon) are a new
  hypothesis and need their own registration.

Decision date: the first full run decides. Output docs/macd_trigger_eval_sp500.json;
the script refuses to overwrite it.

Results (2026-10-06; 501 symbols, signals 2016-01 ~ 2026-09, 200 draws)
-----------------------------------------------------------------------
Threshold 1.97 (null median 0.60). dir t is t in the item's direction;
halves are the mean within-day percentile minus 0.5.

    item                     events  dir t  quarters  halves             verdict
    H1 bearish divergence   220,699  +2.00    49%     -0.0020 / -0.0119  not effective
    H2 sell trigger          12,861  +0.76    44%     +0.0014 / -0.0099  not effective
    H3 buy trigger            1,780  -0.47    51%     -0.0250 / +0.0135  not effective

**Verdict: none effective, none significantly wrong-way.** H1 clears the t
threshold by a hair but fails the 60%-of-quarters rule (49%), and its size is
0.7 percentile point. With B4 (bullish divergence, t +0.16) this leaves no
MACD divergence signal with an edge on US large caps, as on A-shares.

Reported only: sell types break_sma5 -0.05, break_sma10 +0.29,
macd_dead_cross +1.07, vol_price_bearish +0.35, upper_shadow +0.41,
shrinking_new_high -0.49; buy types ma_cross -0.32 (1,588 events),
candle_break +1.70 (192 events, +0.0515 -- small, below the bar, and a new
hypothesis if pursued); bearish divergences with the sell prerequisite passed
+1.74, failed +1.51; bullish with buy prerequisites failed -0.32.

Handling, as decided in advance: all three recorded rejected; the report's
evidence line says "tested on the S&P 500, no edge". Nothing is removed (no
item is significantly wrong-way).

Usage (run as a file: the replay uses worker processes)
--------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\macd_trigger_eval.py --smoke 20   # timing and event counts only
    .\.venv\Scripts\python.exe scripts\macd_trigger_eval.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import (  # noqa: E402  same statistic as B4
    HALF_SPLIT,
    HORIZON,
    MAX_ABS_RETURN,
    MIN_EVENT_DAYS,
    MIN_QUARTER_SHARE,
    QLIB_DATA_DIR,
    SIGNAL_START,
    daily_event_mean,
    directional_t,
    quarter_stats,
)

OUTPUT = REPO / "docs" / "macd_trigger_eval_sp500.json"
DATA_START = "2015-01-01"
SLICE_BARS = 90
N_PERMUTATIONS = 200
MIN_SHIFT, MAX_SHIFT = 130, 600
SIGNIFICANCE = 0.025
SEED = 20261006

SELL_TYPES = ["break_sma5", "break_sma10", "macd_dead_cross", "vol_price_bearish",
              "upper_shadow", "shrinking_new_high"]
BUY_TYPES = ["ma_cross", "candle_break"]

FAMILY = {
    "H1_bearish_divergence": -1,
    "H2_sell_trigger": -1,
    "H3_buy_trigger": +1,
}
REPORTED_ONLY = {
    **{f"R_sell_{t}": -1 for t in SELL_TYPES},
    **{f"R_buy_{t}": +1 for t in BUY_TYPES},
    "R_bearish_prereq_passed": -1,
    "R_bearish_prereq_failed": -1,
    "R_bullish_prereq_failed": +1,
}
NAMES = list(FAMILY) + list(REPORTED_ONLY)


def symbol_events(args: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """One row per replay day: which events the report would have shown first that day."""
    symbol, frame = args
    os.environ.setdefault("MACD_DIVERGENCE_SOURCE", "dif")
    from us_macd_analyzer import (
        compute_indicators,
        detect_buy_signal,
        detect_divergences,
        detect_sell_signal,
    )

    df = frame[["open", "high", "low", "close", "volume"]].copy()
    compute_indicators(df)
    shown: set = set()
    rows, dates = [], []
    for t in range(SLICE_BARS - 1, len(df)):
        day = df.index[t]
        if day < SIGNAL_START:
            continue
        sl = df.iloc[t - SLICE_BARS + 1 : t + 1]
        bull, bear = detect_divergences(sl, lookback=60)
        row = dict.fromkeys(NAMES, False)

        if bear is not None:
            row["H1_bearish_divergence"] = True
            peak = sl.index[bear.price_idx_2]
            sells = detect_sell_signal(sl, bear)
            passed = any(s.prerequisites_met for s in sells)
            row["R_bearish_prereq_passed" if passed else "R_bearish_prereq_failed"] = True
            for s in sells:
                if s.trigger_idx is None:
                    continue
                key = ("sell", peak, s.trigger_type, sl.index[s.trigger_idx])
                if key not in shown:
                    shown.add(key)
                    row["H2_sell_trigger"] = True
                    row[f"R_sell_{s.trigger_type}"] = True

        if bull is not None:
            trough = sl.index[bull.price_idx_2]
            buy = detect_buy_signal(sl, bull)
            if not buy.prerequisites_met:
                row["R_bullish_prereq_failed"] = True
            elif buy.trigger_idx is not None:
                key = ("buy", trough, buy.trigger_type, sl.index[buy.trigger_idx])
                if key not in shown:
                    shown.add(key)
                    row["H3_buy_trigger"] = True
                    row[f"R_buy_{buy.trigger_type}"] = True

        rows.append(row)
        dates.append(day)

    return symbol, pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="datetime"), columns=NAMES)


def load_prices(limit: int | None) -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(D.instruments("sp500"), ["$open", "$high", "$low", "$close", "$volume"],
                       start_time=DATA_START)
    frame.columns = ["open", "high", "low", "close", "volume"]
    prices = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["close"])
        if len(sub) > SLICE_BARS + HORIZON:
            prices[str(symbol)] = sub
    symbols = sorted(prices)[:limit] if limit else sorted(prices)
    return {s: prices[s] for s in symbols}


def replay(prices: dict[str, pd.DataFrame], workers: int) -> dict[str, pd.DataFrame]:
    started, out = time.time(), {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (symbol, ev) in enumerate(pool.map(symbol_events, prices.items(), chunksize=4), 1):
            out[symbol] = ev
            if i % 50 == 0 or i == len(prices):
                print(f"  replay {i}/{len(prices)}  {time.time() - started:.0f}s", flush=True)
    return out


def common_shift(flag3d: np.ndarray, spans: list[tuple[int, int]], k: int) -> np.ndarray:
    """Roll every stock's event columns by the same k, circularly within its own span."""
    out = np.zeros_like(flag3d)
    for j, (lo, hi) in enumerate(spans):
        if hi - lo > 1:
            out[lo:hi, j, :] = np.roll(flag3d[lo:hi, j, :], k % (hi - lo), axis=0)
    return out


def run(workers: int) -> dict:
    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices(None)
    print(f"{len(prices)} symbols", flush=True)
    events = replay(prices, workers)

    cols = {}
    for s, p in prices.items():
        r = p["close"].shift(-HORIZON) / p["open"].shift(-1) - 1
        cols[s] = r.where(r.abs() <= MAX_ABS_RETURN)
    returns = pd.DataFrame(cols).sort_index()
    returns = returns[returns.index >= SIGNAL_START].dropna(how="all")
    dates, symbols = returns.index, list(returns.columns)
    pct = (returns.rank(axis=1, pct=True) - 0.5).to_numpy()
    median_excess = returns.sub(returns.median(axis=1), axis=0).to_numpy()
    mean_excess = returns.sub(returns.mean(axis=1), axis=0).to_numpy()

    flag3d = np.zeros((len(dates), len(symbols), len(NAMES)), dtype=bool)
    spans = []
    for j, s in enumerate(symbols):
        e = events[s].reindex(dates)
        idx = np.flatnonzero(e.notna().all(axis=1).to_numpy())
        spans.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0))
        flag3d[:, j, :] = e[NAMES].fillna(False).to_numpy(dtype=bool)
    quarters = dates.to_period("Q").to_numpy()

    results = {}
    for k, name in enumerate(NAMES):
        direction = FAMILY.get(name, REPORTED_ONLY.get(name))
        f = flag3d[:, :, k]
        stats = quarter_stats(pd.Series(daily_event_mean(pct, f), index=dates), direction)
        n = int((f & ~np.isnan(pct)).sum())
        stats["events"] = n
        stats["median_excess_mean"] = float(np.nanmean(np.where(f, median_excess, np.nan))) if n else None
        stats["mean_excess_mean"] = float(np.nanmean(np.where(f, mean_excess, np.nan))) if n else None
        results[name] = stats

    rng = np.random.default_rng(SEED)
    fam_cols = [NAMES.index(n) for n in FAMILY]
    maxima, started = [], time.time()
    for draw in range(N_PERMUTATIONS):
        k = int(rng.integers(MIN_SHIFT, MAX_SHIFT + 1)) * (1 if rng.random() < 0.5 else -1)
        shifted = common_shift(flag3d[:, :, fam_cols], spans, k)
        maxima.append(max(
            directional_t(daily_event_mean(pct, shifted[:, :, i]), quarters, FAMILY[n])
            for i, n in enumerate(FAMILY)
        ))
        if (draw + 1) % 20 == 0:
            print(f"  permutation {draw + 1}/{N_PERMUTATIONS}  {time.time() - started:.0f}s", flush=True)
    threshold = float(np.quantile(maxima, 1 - SIGNIFICANCE))

    verdicts = {}
    for name, d in FAMILY.items():
        r = results[name]
        dt, first, second = r.get("directional_t"), r.get("first_half_mean"), r.get("second_half_mean")
        checks = {
            "t_clears_threshold": dt is not None and dt >= threshold,
            "quarters_in_direction": r.get("share_in_direction", 0) >= MIN_QUARTER_SHARE,
            "both_halves_in_direction": first is not None and second is not None
                                        and first * d > 0 and second * d > 0,
        }
        verdicts[name] = {"effective": all(checks.values()),
                          "significantly_wrong_direction": dt is not None and -dt >= threshold,
                          **checks}

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "universe": "sp500", "symbols": len(symbols),
        "signal_dates": [str(dates.min().date()), str(dates.max().date())],
        "halves_split": str(HALF_SPLIT.date()), "horizon": HORIZON,
        "permutation": {"draws": N_PERMUTATIONS, "shift": [MIN_SHIFT, MAX_SHIFT], "common_k": True,
                        "threshold": threshold, "median_of_maxima": float(np.median(maxima))},
        "results": results, "verdicts": verdicts,
    }


def smoke(n: int, workers: int) -> None:
    """Timing and event counts only -- no return is computed."""
    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices(n)
    started = time.time()
    events = replay(prices, workers)
    total = pd.concat(events.values()).sum()
    print(f"{len(prices)} symbols in {time.time() - started:.0f}s; events: "
          + ", ".join(f"{k} {int(v)}" for k, v in total.items() if k in FAMILY or k.startswith("R_")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", type=int, default=0, help="first N symbols, counts and timing only")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.smoke:
        smoke(args.smoke, args.workers)
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists; the first full run decides. Remove it only to redo a broken run.")
        return 1
    payload = run(args.workers)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, v in payload["verdicts"].items():
        r = payload["results"][name]
        print(f"{name:24s} dir t {r.get('directional_t')}  events {r['events']}  "
              f"effective {v['effective']}  (threshold {payload['permutation']['threshold']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
