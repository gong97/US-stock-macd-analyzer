r"""Do the six skills that rank the daily report pick anything on US stocks?

Why test this
-------------
The daily report sorts tickers by the composite score from signal_detector.py:

    score = (skill1 + skill2 + skill5) * skill6 + (1 if a bullish MACD
            divergence exists in the last 60 bars), zeroed by skill3 / skill4

The rules came in with the initial commit (285a1ed), taken from a cited
source, and have never been tested on US data. The same six skills, with
turnover where this repo uses relative volume, were tested in the A-share
repo and revised on 2026-09-28 (5da22d3): skill 1's volume condition pointed
the wrong way (t -4.36), "trend up" was negative at short horizons (t -1.85),
and skills 1 and 5 left the score. That is a reason to test here, not a
result to copy: different market, different volume measure.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- The A-share results above, and its method (scripts/turning_point_confirm.py,
  scripts/tech_signal_permutation.py in that repo).
- US zero point and skew (scripts/median_zero_point.py): median-relative
  excess +0.13% on the S&P 500, skew +0.38.
- A timing smoke run (`--smoke`) printing run time and event counts per
  flag only. No return of any kind was computed before this was committed.
- Nothing else about how these flags relate to US returns.

Definitions
-----------
    Universe   sp500 (current constituents, 503), qlib store, yfinance-adjusted.
               Survivorship-biased: today's members projected back. Every
               statistic is relative to the same day's survivors, which limits
               but does not remove the bias.
    Flags      Computed by calling the production functions -- skill_1..6,
               compute_composite_score, detect_divergences(lookback=60) -- on
               each day's trailing 90 bars, with compute_indicators run on the
               full history. The report fetches 300 bars; every rule reads at
               most the last 66, and the EMA difference at 90+ bars of warm-up
               is negligible, so this reproduces what the report would have
               shown that day. No reimplementation.
    Signal     2016-01-01 onward, through the last day with a full label.
    Return     close[t+10] / open[t+1] - 1, as the model's label; |r| > 200%
               dropped (MaskExtremeLabel).
    Statistic  Percentile of each stock's 10-day return among all stocks that
               day, minus 0.5 (zero for random stock-days by construction, so
               the median zero point does not apply). Per flag: mean over the
               day's events -> mean over event days in a quarter (quarters with
               fewer than 5 event days dropped) -> t = mean / (sd / sqrt(n))
               across quarters.
    Halves     2016Q1-2021Q2 / 2021Q3 onward.

Two families, each with its own direction:

    Bonus (expected positive), 6:
      B1 skill1 scored   skill1 & skill6, no danger
      B2 skill2 scored   skill2 & skill6, no danger
      B3 skill5 scored   skill5 & skill6, no danger
      B4 divergence      bullish divergence in the last 60 bars, no danger
      B5 score >= 1      what the report labels "Watch" or better
      B6 score >= 2      what it labels "Strong Buy"
    Danger (expected negative), 2:
      D1 skill3          RV > 3 and |daily change| < 7%
      D2 skill4          RV > 4, change > 5%, close > 80% of the 60-day high

Pre-registered criteria (written 2026-09-29, before any return was computed)
----------------------------------------------------------------------------
A flag is effective when all three hold, in its family's direction:
    1. directional t >= the family's permutation threshold: each stock's flag
       columns are shifted together, circularly within that stock's own date
       range, by k drawn from +/-[30, 600] sessions; 200 draws; per draw the
       maximum directional t across the family; threshold = 97.5th percentile
       of those maxima
    2. >= 60% of quarters in the expected direction
    3. both halves' means in the expected direction

Reported, not used to decide
----------------------------
- Components alone: skill1, skill2, skill5, skill6, divergence without the
  score's conditions; the t of each in its family direction.
- Mean-relative and median-relative excess return for each flag (the latter
  to compare with the +0.13% zero point, not with 0).
- Event counts and share of stock-days flagged.

Decided in advance
------------------
- Bonus flag effective -> it stays in the score; recorded as confirmed.
- Bonus flag not effective -> recorded as "no measurable edge on US large
  caps". If B5 and B6 both fail, propose to the user that the report stop
  sorting and labelling by the score and show the skills as description
  (the A-share precedent, 77a026a). No report change without the user.
- Bonus flag significantly in the WRONG direction (t <= -threshold) ->
  propose removing it from the score.
- Danger flag effective -> the override stays; confirmed.
- Danger flag not effective -> the override stays (it only zeroes a score),
  recorded as unvalidated. A null result is not a reason to remove a guard.
- Other thresholds for these rules are a new hypothesis, and must clear a
  permutation threshold for the whole sweep (the A-share sweep: best of 57
  variants t 2.89 against a threshold of 5.74).

Decision date: the first full run decides. Results go to
docs/skill_eval_sp500.json; the script refuses to overwrite it.

Results (2026-09-29, 503 symbols, signals 2016-01 to 2026-09, 200 draws)
------------------------------------------------------------------------
Thresholds: bonus 2.63, danger 1.71. dir t is t in the family's expected
direction; halves are the mean within-day percentile minus 0.5.

    flag                 dir t  quarters  halves             events  verdict
    B1 skill1 scored     -1.60    42%     -0.0045 / -0.0066   67154  not effective
    B2 skill2 scored     -2.13    42%     -0.0078 / -0.0129   19286  not effective
    B3 skill5 scored     +1.16    53%     +0.0096 / +0.0201    2384  not effective
    B4 divergence        +0.16    58%     -0.0009 / +0.0022  113345  not effective
    B5 score >= 1        +0.22    58%     -0.0007 / +0.0018  192960  not effective
    B6 score >= 2        -2.07    37%     -0.0151 / -0.0155    9119  not effective
    D1 skill3            +0.38    53%     -0.0049 / +0.0002    9440  not effective
    D2 skill4            +1.94    63%     -0.0247 / -0.0048    2329  EFFECTIVE

**Verdict.** No bonus flag is effective: the composite score has no
measurable edge on US large caps. None is significantly in the wrong
direction by the registered rule (-2.63), though B2 and B6 lean negative in
both halves -- "Strong Buy" (B6) sits 1.5 percentile points below the day's
median in each half. That lean is a description, not a finding. Skill4
(extreme danger) is effective; skill3 is not.

Handling, as decided in advance: B5 and B6 both failed, so the proposal to
the user is to stop sorting and labelling the report by the score. Nothing
qualifies for removal as wrong-way. Both danger overrides stay; skill3 is
recorded as unvalidated.

Why the danger threshold (1.71) is below 1.96: the permuted maxima centre at
-0.12, not near zero. Names that trip high-RV rules are volatile and, over
2016-2026, outperformed on random dates of their own; shifting within each
stock keeps that and removes only the timing. Skill4 underperforms its own
stock's other days, which is the claim.

Reported only: skill1 alone t -2.03 (35% of quarters), trend filter (skill6)
alone -1.59, divergence alone +0.17. Median-relative excess of the bonus
flags ranges from +0.00% (B6) to +0.21% (B4), around the +0.13% zero point;
mean-relative from -0.13% (B6) to +0.10% (B4).

Usage
-----
    .\.venv\Scripts\python.exe scripts\skill_eval.py --smoke 5    # timing + counts only
    .\.venv\Scripts\python.exe scripts\skill_eval.py

Must run as a file (multiprocessing re-imports the main module on Windows).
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

OUTPUT = REPO / "docs" / "skill_eval_sp500.json"
QLIB_DATA_DIR = str(Path.home() / ".qlib" / "qlib_data" / "us_data")

DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
HALF_SPLIT = pd.Timestamp("2021-07-01")
HORIZON = 10
MAX_ABS_RETURN = 2.0
SLICE_BARS = 90
MIN_EVENT_DAYS = 5
MIN_QUARTER_SHARE = 0.60
N_PERMUTATIONS = 200
MIN_SHIFT, MAX_SHIFT = 30, 600
SIGNIFICANCE = 0.025
SEED = 20260929

RAW_FLAGS = ["s1", "s2", "s3", "s4", "s5", "s6", "div", "score"]

FAMILIES = {
    "bonus": {
        "direction": +1,
        "members": {
            "B1_skill1_scored": "skill1 & skill6, no danger",
            "B2_skill2_scored": "skill2 & skill6, no danger",
            "B3_skill5_scored": "skill5 & skill6, no danger",
            "B4_divergence": "bullish divergence in last 60 bars, no danger",
            "B5_score_ge_1": "composite score >= 1",
            "B6_score_ge_2": "composite score >= 2 (Strong Buy)",
        },
    },
    "danger": {
        "direction": -1,
        "members": {
            "D1_skill3": "RV > 3, |change| < 7%",
            "D2_skill4": "RV > 4, change > 5%, near 60-day high",
        },
    },
}
REPORTED_ONLY = {
    "R_skill1": +1, "R_skill2": +1, "R_skill5": +1, "R_skill6": +1, "R_divergence": +1,
}


# ── Flags: production functions on trailing slices ────────────────────────────


def symbol_flags(args: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """Raw flags for one symbol, one row per signal date."""
    symbol, frame = args
    os.environ.setdefault("MACD_DIVERGENCE_SOURCE", "dif")

    from signal_detector import (
        compute_composite_score,
        skill_1_pullback_to_ma,
        skill_2_low_zone_activity,
        skill_3_high_rv_risk,
        skill_4_high_zone_surge_risk,
        skill_5_low_volume_consolidation,
        skill_6_trend_filter,
    )
    from us_macd_analyzer import compute_indicators, detect_divergences

    df = frame[["open", "close", "volume"]].copy()
    compute_indicators(df)

    rows, dates = [], []
    for t in range(SLICE_BARS - 1, len(df)):
        if df.index[t] < SIGNAL_START:
            continue
        sl = df.iloc[t - SLICE_BARS + 1 : t + 1]
        bullish, _ = detect_divergences(sl, lookback=60)
        div = bullish is not None
        score, _ = compute_composite_score(sl, has_macd_divergence=div)
        rows.append((
            skill_1_pullback_to_ma(sl),
            skill_2_low_zone_activity(sl),
            skill_3_high_rv_risk(sl),
            skill_4_high_zone_surge_risk(sl),
            skill_5_low_volume_consolidation(sl),
            skill_6_trend_filter(sl),
            div,
            float(score),
        ))
        dates.append(df.index[t])

    out = pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="datetime"), columns=RAW_FLAGS)
    return symbol, out


def load_prices(symbols_limit: int | None) -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(
        D.instruments("sp500"), ["$open", "$close", "$volume"], start_time=DATA_START
    )
    frame.columns = ["open", "close", "volume"]
    prices = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["close"])
        if len(sub) > SLICE_BARS + HORIZON:
            prices[str(symbol)] = sub
    symbols = sorted(prices)
    if symbols_limit:
        symbols = symbols[:symbols_limit]
    return {s: prices[s] for s in symbols}


def compute_all_flags(prices: dict[str, pd.DataFrame], workers: int) -> dict[str, pd.DataFrame]:
    started = time.time()
    flags = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (symbol, f) in enumerate(pool.map(symbol_flags, prices.items(), chunksize=4), 1):
            flags[symbol] = f
            if i % 50 == 0 or i == len(prices):
                print(f"  flags {i}/{len(prices)}  {time.time() - started:.0f}s", flush=True)
    return flags


def derived_flags(raw: pd.DataFrame) -> pd.DataFrame:
    """The registered flags, from one symbol's raw flags."""
    danger = raw["s3"] | raw["s4"]
    safe = ~danger
    return pd.DataFrame({
        "B1_skill1_scored": raw["s1"] & raw["s6"] & safe,
        "B2_skill2_scored": raw["s2"] & raw["s6"] & safe,
        "B3_skill5_scored": raw["s5"] & raw["s6"] & safe,
        "B4_divergence": raw["div"] & safe,
        "B5_score_ge_1": raw["score"] >= 1,
        "B6_score_ge_2": raw["score"] >= 2,
        "D1_skill3": raw["s3"],
        "D2_skill4": raw["s4"],
        "R_skill1": raw["s1"],
        "R_skill2": raw["s2"],
        "R_skill5": raw["s5"],
        "R_skill6": raw["s6"],
        "R_divergence": raw["div"],
    }, index=raw.index)


# ── Returns and statistics ────────────────────────────────────────────────────


def forward_returns(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide [date x symbol] 10-session return from the next open."""
    cols = {}
    for symbol, p in prices.items():
        r = p["close"].shift(-HORIZON) / p["open"].shift(-1) - 1
        cols[symbol] = r.where(r.abs() <= MAX_ABS_RETURN)
    return pd.DataFrame(cols).sort_index()


def quarter_stats(daily: pd.Series, direction: int) -> dict:
    """daily: per-day mean over events (NaN on no-event days)."""
    daily = daily.dropna()
    if daily.empty:
        return {"t": None, "quarters": 0}
    q = daily.groupby(daily.index.to_period("Q"))
    counts = q.size()
    means = q.mean()[counts >= MIN_EVENT_DAYS]
    n = len(means)
    if n < 3:
        return {"t": None, "quarters": n}
    sd = means.std(ddof=1)
    t = float(means.mean() / (sd / np.sqrt(n))) if sd > 0 else None
    first = means[means.index.start_time < HALF_SPLIT]
    second = means[means.index.start_time >= HALF_SPLIT]
    return {
        "mean": float(means.mean()),
        "t": t,
        "directional_t": None if t is None else t * direction,
        "quarters": n,
        "share_in_direction": float(((means * direction) > 0).mean()),
        "first_half_mean": float(first.mean()) if len(first) else None,
        "second_half_mean": float(second.mean()) if len(second) else None,
        "event_days": int(daily.size),
    }


def daily_event_mean(values: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Per-day mean of *values* over flagged, valid cells. values/flags: [date x symbol]."""
    valid = flags & ~np.isnan(values)
    total = np.where(valid, values, 0.0).sum(axis=1)
    count = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def directional_t(daily: np.ndarray, quarters: np.ndarray, direction: int) -> float:
    """Fast t for permutation draws; same rules as quarter_stats."""
    s = pd.Series(daily, index=quarters).dropna()
    if s.empty:
        return -np.inf
    g = s.groupby(level=0)
    means = g.mean()[g.size() >= MIN_EVENT_DAYS]
    if len(means) < 3:
        return -np.inf
    sd = means.std(ddof=1)
    return float(direction * means.mean() / (sd / np.sqrt(len(means)))) if sd > 0 else -np.inf


def shift_within_spans(flag3d: np.ndarray, spans: list[tuple[int, int]], rng) -> np.ndarray:
    """Circularly shift each symbol's flags (all flag columns together) within its span."""
    out = np.zeros_like(flag3d)
    for j, (lo, hi) in enumerate(spans):
        length = hi - lo
        if length <= 2 * MAX_SHIFT:
            k = int(rng.integers(MIN_SHIFT, max(MIN_SHIFT + 1, length - MIN_SHIFT)))
        else:
            k = int(rng.integers(MIN_SHIFT, MAX_SHIFT + 1)) * (1 if rng.random() < 0.5 else -1)
        out[lo:hi, j, :] = np.roll(flag3d[lo:hi, j, :], k, axis=0)
    return out


def run(workers: int) -> dict:
    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices(None)
    print(f"{len(prices)} symbols", flush=True)
    raw = compute_all_flags(prices, workers)

    returns = forward_returns(prices)
    returns = returns[returns.index >= SIGNAL_START]
    returns = returns.dropna(how="all")
    dates = returns.index
    symbols = list(returns.columns)
    pct = returns.rank(axis=1, pct=True) - 0.5
    median_excess = returns.sub(returns.median(axis=1), axis=0)
    mean_excess = returns.sub(returns.mean(axis=1), axis=0)

    names = [n for fam in FAMILIES.values() for n in fam["members"]] + list(REPORTED_ONLY)
    flag3d = np.zeros((len(dates), len(symbols), len(names)), dtype=bool)
    spans = []
    for j, s in enumerate(symbols):
        d = derived_flags(raw[s]).reindex(dates)
        present = d.notna().all(axis=1).to_numpy()
        idx = np.flatnonzero(present)
        spans.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0))
        flag3d[:, j, :] = d[names].fillna(False).to_numpy(dtype=bool)

    pct_v = pct.to_numpy()
    quarters = dates.to_period("Q").to_numpy()

    results = {}
    for k, name in enumerate(names):
        direction = next(
            (fam["direction"] for fam in FAMILIES.values() if name in fam["members"]),
            REPORTED_ONLY.get(name, +1),
        )
        f = flag3d[:, :, k]
        daily = pd.Series(daily_event_mean(pct_v, f), index=dates)
        stats = quarter_stats(daily, direction)
        stats["events"] = int((f & ~np.isnan(pct_v)).sum())
        stats["share_of_stock_days"] = float(stats["events"] / (~np.isnan(pct_v)).sum())
        stats["median_excess_mean"] = float(
            np.nanmean(np.where(f, median_excess.to_numpy(), np.nan))
        ) if stats["events"] else None
        stats["mean_excess_mean"] = float(
            np.nanmean(np.where(f, mean_excess.to_numpy(), np.nan))
        ) if stats["events"] else None
        results[name] = stats

    rng = np.random.default_rng(SEED)
    fam_cols = {
        fam: [names.index(n) for n in spec["members"]] for fam, spec in FAMILIES.items()
    }
    maxima = {fam: [] for fam in FAMILIES}
    started = time.time()
    for draw in range(N_PERMUTATIONS):
        shifted = shift_within_spans(flag3d, spans, rng)
        for fam, spec in FAMILIES.items():
            ts = [
                directional_t(daily_event_mean(pct_v, shifted[:, :, c]), quarters, spec["direction"])
                for c in fam_cols[fam]
            ]
            maxima[fam].append(max(ts))
        if (draw + 1) % 20 == 0:
            print(f"  permutation {draw + 1}/{N_PERMUTATIONS}  {time.time() - started:.0f}s", flush=True)

    thresholds = {fam: float(np.quantile(m, 1 - SIGNIFICANCE)) for fam, m in maxima.items()}

    verdicts = {}
    for fam, spec in FAMILIES.items():
        for name in spec["members"]:
            r = results[name]
            dt = r.get("directional_t")
            first, second = r.get("first_half_mean"), r.get("second_half_mean")
            d = spec["direction"]
            checks = {
                "t_clears_threshold": dt is not None and dt >= thresholds[fam],
                "quarters_in_direction": r.get("share_in_direction", 0) >= MIN_QUARTER_SHARE,
                "both_halves_in_direction": (
                    first is not None and second is not None and first * d > 0 and second * d > 0
                ),
            }
            wrong_way = dt is not None and -dt >= thresholds[fam]
            verdicts[name] = {
                "effective": all(checks.values()),
                "significantly_wrong_direction": wrong_way,
                **checks,
            }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "universe": "sp500",
        "symbols": len(symbols),
        "signal_dates": [str(dates.min().date()), str(dates.max().date())],
        "horizon": HORIZON,
        "permutation": {
            "draws": N_PERMUTATIONS,
            "thresholds": thresholds,
            "median_of_maxima": {f: float(np.median(m)) for f, m in maxima.items()},
        },
        "results": results,
        "verdicts": verdicts,
    }


def print_report(payload: dict) -> None:
    th = payload["permutation"]["thresholds"]
    print(f"\nthresholds: bonus {th['bonus']:.2f}, danger {th['danger']:.2f} "
          f"(median of permuted maxima: {payload['permutation']['median_of_maxima']})")
    print(f"{'flag':<20}{'dir t':>8}{'quarters':>10}{'halves':>18}{'events':>9}"
          f"{'med-exc':>9}{'mean-exc':>9}  verdict")
    for name, r in payload["results"].items():
        v = payload["verdicts"].get(name)
        verdict = "reported only" if v is None else (
            "EFFECTIVE" if v["effective"] else
            ("WRONG WAY" if v["significantly_wrong_direction"] else "not effective"))
        dt = r.get("directional_t")
        halves = (f"{r['first_half_mean']:+.4f}/{r['second_half_mean']:+.4f}"
                  if r.get("first_half_mean") is not None and r.get("second_half_mean") is not None
                  else "-")
        print(f"{name:<20}{(f'{dt:+.2f}' if dt is not None else '-'):>8}"
              f"{r.get('share_in_direction', 0):>9.0%} {halves:>18}{r['events']:>9}"
              f"{(r['median_excess_mean'] or 0):>+9.2%}{(r['mean_excess_mean'] or 0):>+9.2%}  {verdict}")


def smoke(n: int, workers: int) -> None:
    """Timing and event counts only. Computes no returns."""
    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices(n)
    started = time.time()
    raw = compute_all_flags(prices, workers)
    elapsed = time.time() - started
    days = sum(len(f) for f in raw.values())
    print(f"{len(raw)} symbols, {days} symbol-days in {elapsed:.0f}s "
          f"({elapsed / max(days, 1) * 1000:.2f} ms/day with {workers} workers)")
    counts = pd.concat([derived_flags(f) for f in raw.values()]).sum()
    print("events per flag:\n" + counts.to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", type=int, default=0,
                        help="timing and event counts on N symbols; computes no returns")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    if args.smoke:
        smoke(args.smoke, args.workers)
        return 0

    if OUTPUT.exists():
        print(f"{OUTPUT.relative_to(REPO)} exists: the registered test has run. "
              "Re-running on the same data is a new hypothesis.", file=sys.stderr)
        return 1

    payload = run(args.workers)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_report(payload)
    print(f"\nwritten: {OUTPUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
