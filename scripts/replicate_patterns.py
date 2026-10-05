r"""Replicating the A-share chart-pattern tests on US stocks: 29 detectors, then the prior-move control.

Why test this
-------------
Last item of the first A-share replication batch (see scripts/replicate_cross_section.py and
scripts/replicate_timing.py). In the A-share repo (Macd-Qlib-Analyzer), with the same detector code:

  pattern_backtest.py (2020-03 ~ 2026-09, 300 random A-shares, daily replay):
    none of 29 detectors moved in its pattern's direction (permutation threshold dir t +5.02, best +2.08);
    continuation gap (labelled bullish) was REVERSE-effective: dir t -6.67, 23/26 quarters underperforming;
    listed only: bullish detectors pooled -0.0229 (t -4.64), bearish pooled -0.0071 (t -1.96).
  pattern_pastreturn_control.py: controlling for the past 5/20/60-day returns explained most of it --
    bullish pooled residual -0.0093 (t -2.21), continuation gap -0.0228 (t -1.95), bearish +0.0004 (t +0.13);
    threshold |t| 3.86, none had information beyond the prior move. Reading: A-share short-term reversal.

This repo's replicate_cross_section.py found US short-term reversal at about a third of the A-share size
on broad, and none on the S&P 500. If the A-share pattern results are "reversal under another name", the
US raw numbers should sit much closer to zero.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share results above and both A-share scripts' designs.
- This repo's replication results so far (reversal broad t 4.65 / sp500 0.93; overheating fails;
  market-cold and risk rules fail).
- Code parity, 2026-10-04: after blanking string constants and normalising import style, all 29 detector
  modules and screener.py have identical ASTs in both repos; at runtime the detector registry (flags,
  modules, pre-screen gates), bullish / bearish / reversal sets, PERIOD 300, LOOKBACK 120 and every
  screener threshold are equal. Only docstrings, comments, import style and US env-var overrides differ.
- Data shape: broad 3000 survivors, 2015-01 ~ 2026-10, OHLCV present.
- No US pattern return had been computed when this was committed. Seen: the --smoke run on 3 stocks
  (event counts only: 0 ~ 59 per detector, 26 s) and a pipeline check on AAPL / F / PLUG windows
  (0 exceptions in any detector; most detectors are skipped by their screener gate on most days, which is
  why the replay is fast).

Definitions (differences from the A-share scripts are marked *)
---------------------------------------------------------------
    Sample      300 stocks drawn from broad with a fixed seed (needs >= 600 sessions of data).
              * Survivors only: no delisted stocks exist in this data (A-shares: drawn in 2019 incl. later
                delistings).
    Sessions    rows with open/high/low/close present and volume > 0 (A-shares: suspended days dropped).
    Replay      from the 300th session on, every session take the trailing 300 bars (config.PERIOD) and run
                detect_all_patterns' flow: detectors whose screener gate fails are skipped, a detector that
                raises counts as no result. All 29 treated as enabled; no adjudication, no "one per stock".
    Visible     at least one returned pattern ends within 30 calendar days of the day.
    Event       the day visibility switches on; same stock and detector, < 10 sessions after the previous
                event -> not counted. Signal days from 2016-01-01 (in practice from ~2016-03, after warm-up).
    Return    * close[t+10] / open[t+1] - 1, |r| > 200% dropped (this repo's convention; A-shares dropped
                entries blocked by a limit-up open instead -- the US has no daily limit).
    Statistic * percentile of the 10-day return among all of broad that day, minus 0.5 (A-shares ranked
                within the 300-stock sample: same quantity, less noise here). Day mean over events -> quarter
                mean (< 5 event days dropped) -> t across quarters. Gate: < 8 quarters -> too few to judge.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split; A-shares split at 2023Q3).
    Direction   bullish detectors (pattern_detector._BULLISH_PATTERNS) expected > 0, bearish < 0.

Part A -- 29 detectors (mirrors pattern_backtest.py)
    Threshold   every stock's event flags shifted circularly within its replay span by the same k
                (+/-[30, 600] sessions), 200 draws, 97.5th percentile of the per-draw max directional t.
Part B -- prior-move control (mirrors pattern_pastreturn_control.py)
    Items       H1 bullish pooled (any bullish detector's event that day), H2 continuation gap,
                H3 bearish pooled.
    Residual  * each day, OLS over all of broad of the percentile on the past 5/20/60-day return ranks
                (minus 0.5) and their squares (A-shares: over the 300-stock sample); events scored on the
                residual.
    Threshold   the three event series shifted together with part A's draws, 97.5th percentile of the
                per-draw max |t| (two-sided: information beyond the prior move, either sign).

Pre-registered criteria (written 2026-10-04, before any US pattern event or return was computed)
------------------------------------------------------------------------------------------------
Part A, family of 29. After the quarter gate:
    effective           directional t >= threshold, >= 60% of quarters in the expected direction,
                        both halves in the expected direction
    reverse-effective   the same three conditions with the direction reversed
    otherwise           not effective
Part B, family of 3. "Information beyond the prior move" when the residual's |t| >= threshold,
    >= 60% of quarters share the sign of the mean, and both halves share it. Otherwise none.

Reported, not used to decide
----------------------------
- Part B raw (uncontrolled) numbers next to the A-share raw and residual numbers; events' median
  20-day-return rank.
- Part B raw and residual for the S&P 500 members inside the sample (large caps).
- Event counts and visible share per detector.

Decided in advance
------------------
- Part A any effective -> that pattern carries information in the US, unlike A-shares; record it. No change
  to this repo's report without the user.
- Part A none effective -> same as A-shares: the detectors as implemented carry no directional information.
- Part B: if the raw bullish / gap underperformance is much smaller than in A-shares, the A-share "bullish
  patterns underperform" is mostly A-share reversal; if a residual passes, US patterns add something
  beyond the prior move.
- Changing horizon, cooldown, sample or universe after seeing results is a new hypothesis.

Results (2026-10-04; 300 stocks incl. 52 S&P 500 members, 2016Q1 ~ 2026Q3 = 43 quarters; 200 draws)
----------------------------------------------------------------------------------------------------
Part A (threshold dir t >= +7.15, null median +2.71) -- **none effective, none reverse-effective, as in
A-shares**; 24 not effective, 5 too few to judge (both head-and-shoulders, descending triangle, bearish
rectangle, triple top). The top three are below even the null median:
    MORNING_STAR +2.49 (29/42 quarters)   FALLING_WEDGE +2.28 (25/37)   BEAR_FLAG +2.22 (27/42)
Continuation gap -0.0212, dir t -1.64, 29/43 quarters underperforming: the A-share sign (-0.0910, t -6.67,
reverse-effective) at a quarter of the size, and not significant.

Part B (threshold |t| >= 6.46, null median 1.67) -- **none has information beyond the prior move**:
                       events  p20 rank   raw               residual          | A-share raw / residual
    H1 bullish          15359    0.72     -0.0055 t -1.35   -0.0031 t -0.92   | -0.0229 t -4.64 / -0.0093 t -2.21
    H2 continuation gap  2577    0.92     -0.0212 t -1.64   -0.0069 t -0.64   | -0.0910 t -6.67 / -0.0228 t -1.95
    H3 bearish          15902    0.23     -0.0022 t -0.51   -0.0007 t -0.18   | -0.0071 t -1.96 / +0.0004 t +0.13
Listed only, S&P 500 members: raw H1 +0.0088 (t +0.98), H2 +0.0144 (+0.70), H3 +0.0168 (+2.23) -- no
underperformance after bullish patterns among large caps (survivors flatter H3).

Reading: as in A-shares, the detectors carry no direction. The A-share "bullish patterns underperform" is
mostly A-share short-term reversal: US bullish events follow larger prior gains (median 20-day rank 0.72 vs
0.51 in A-shares) yet underperform a quarter as much, in line with US reversal at about a third of the
A-share size on broad and none among large caps (replicate_cross_section.py).

Found after the run -- the permutation leaks. Every stock is shifted by the same k; with k in about
[-130, -30] the shifted events land inside the stretch that formed the pattern (lookback 120), so their next
10 days are the move that later produced it. The eight largest part-A draws all had k between -57 and -34
(max dir t +20.0, falling channel; part B H3 residual t -16.0), and about five draws decide a 97.5%
quantile of 200. With leak-free shifts (|k| in [130, 600], diagnostic only) the thresholds would be +4.27
and 3.47. The observed values (+2.49, 0.92) are below the null medians either way: no verdict changes. The
A-share pattern scripts share the design; the A-share control's leak-free threshold is 3.06 (registered
3.86, observed 2.21), so its verdict does not change either. Future common-shift nulls need
|k| > lookback + horizon.

Usage (run as a file: multiprocessing)
--------------------------------------
    .\.venv\Scripts\python.exe scripts\replicate_patterns.py --smoke   # 3 stocks: time and event counts only
    .\.venv\Scripts\python.exe scripts\replicate_patterns.py           # replay (~1 h, resumable) + tests
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from skill_eval import QLIB_DATA_DIR, daily_event_mean, forward_returns  # noqa: E402

OUTPUT = REPO / "docs" / "replicate_patterns.json"
CACHE_DIR = REPO / "cache" / "pattern_replay"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
SPLIT = pd.Timestamp("2021-07-01")
WINDOW = 300
VISIBLE_DAYS = 30
COOLDOWN = 10
SAMPLE_N, MIN_ROWS = 300, 600
MIN_DAYS, MIN_QUARTERS, MIN_SHARE = 5, 8, 0.6
DRAWS, MIN_SHIFT, MAX_SHIFT, SIG = 200, 30, 600, 0.025
SEED = 20261004
PAST = (5, 20, 60)
ASHARE_B = {"H1_bullish": "raw -0.0229 t -4.64, resid -0.0093 t -2.21",
            "H2_continuation_gap": "raw -0.0910 t -6.67, resid -0.0228 t -1.95",
            "H3_bearish": "raw -0.0071 t -1.96, resid +0.0004 t +0.13"}


def _pd():
    import pattern_recognition.pattern_detector as pdm

    return pdm


def flag_names() -> list[str]:
    return [f for f, _, _ in _pd()._DETECTORS]


def expected_sign(flag: str) -> int:
    pdm = _pd()
    name = flag[len("DETECT_"):]
    if name in pdm._BULLISH_PATTERNS:
        return 1
    if name in pdm._BEARISH_PATTERNS:
        return -1
    raise KeyError(flag)


# ---------------------------------------------------------------- replay

def _end_date(window: pd.DataFrame, pattern):
    """Same as the report's _pattern_end_date: a pattern without a usable end counts as stale."""
    try:
        return window.index[pattern.end_idx]
    except Exception:
        return pd.Timestamp.min


def replay(args) -> str:
    """Replay one stock; cache per-session visibility for each detector (own sessions only)."""
    code, df = args
    path = CACHE_DIR / f"{code}.parquet"
    if path.exists():
        return "cached"
    logging.disable(logging.CRITICAL)
    from pattern_recognition import config
    from pattern_recognition.screener import screen

    detectors = _pd()._DETECTORS
    ohlcv = df[["open", "high", "low", "close", "volume"]]
    dates = ohlcv.index
    start = max(WINDOW - 1, int(dates.searchsorted(SIGNAL_START)))
    visible = {f: np.zeros(len(df), dtype=bool) for f, _, _ in detectors}
    for t in range(start, len(df)):
        window = ohlcv.iloc[t - WINDOW + 1:t + 1]
        gates = screen(window)
        cutoff = dates[t] - pd.Timedelta(days=VISIBLE_DAYS)
        for flag, fn, prereq in detectors:
            if prereq is not None and not getattr(gates, prereq, True):
                continue
            try:
                found = fn(window, lookback=config.LOOKBACK) or []
            except Exception:
                found = []
            if any(_end_date(window, p) >= cutoff for p in found):
                visible[flag][t] = True
    out = pd.DataFrame({f"v_{f}": v for f, v in visible.items()}, index=dates).iloc[start:]
    tmp = path.with_suffix(".tmp")
    out.to_parquet(tmp)
    tmp.replace(path)
    return "done"


def onsets(visible: np.ndarray) -> np.ndarray:
    """Visibility switching on is an event; < COOLDOWN sessions after the previous event is not."""
    events = np.zeros(len(visible), dtype=bool)
    last, prev = -COOLDOWN, False
    for i, v in enumerate(visible):
        if v and not prev and i - last >= COOLDOWN:
            events[i] = True
            last = i
        prev = v
    return events


# ---------------------------------------------------------------- data

def load_broad() -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(D.instruments("broad"), ["$open", "$high", "$low", "$close", "$volume"],
                       start_time=DATA_START)
    frame.columns = ["open", "high", "low", "close", "volume"]
    out = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["open", "high", "low", "close"])
        sub = sub[sub["volume"] > 0]
        if len(sub) > 200:
            out[str(symbol)] = sub
    return out


def draw_sample(prices: dict[str, pd.DataFrame]) -> list[str]:
    eligible = sorted(s for s, p in prices.items() if len(p) >= MIN_ROWS)
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(eligible, size=SAMPLE_N, replace=False).tolist())


def residualize(pct: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Each day, OLS over broad of the percentile on past-return ranks (-0.5) and their squares."""
    ranks = [((close / close.shift(h) - 1).rank(axis=1, pct=True) - 0.5)
             .reindex(index=pct.index, columns=pct.columns).to_numpy(float) for h in PAST]
    y_all = pct.to_numpy(float)
    out = np.full_like(y_all, np.nan)
    for i in range(y_all.shape[0]):
        y = y_all[i]
        cols = [np.ones_like(y)]
        for r in ranks:
            cols += [r[i], r[i] ** 2]
        X = np.column_stack(cols)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if ok.sum() < X.shape[1] + 20:
            continue
        beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        out[i, ok] = y[ok] - X[ok] @ beta
    return pd.DataFrame(out, index=pct.index, columns=pct.columns)


# ---------------------------------------------------------------- statistics

def quarter_means(daily: np.ndarray, quarters: np.ndarray) -> pd.Series:
    s = pd.Series(daily, index=quarters).dropna()
    if s.empty:
        return s
    g = s.groupby(level=0)
    return g.mean()[g.size() >= MIN_DAYS]


def summarize(q: pd.Series) -> dict:
    n = len(q)
    nan = float("nan")
    if n < 2:
        return {"n": n, "mean": nan, "t": nan, "pos": int((q > 0).sum()), "neg": int((q < 0).sum()),
                "first": nan, "second": nan}
    sd = q.std(ddof=1)
    first = q[[p.start_time < SPLIT for p in q.index]]
    second = q[[p.start_time >= SPLIT for p in q.index]]
    return {"n": n, "mean": float(q.mean()), "t": float(q.mean() / (sd / np.sqrt(n))) if sd > 0 else nan,
            "pos": int((q > 0).sum()), "neg": int((q < 0).sum()),
            "first": float(first.mean()) if len(first) else nan,
            "second": float(second.mean()) if len(second) else nan}


def verdict_a(s: dict, sign: int, thr: float) -> str:
    if s["n"] < MIN_QUARTERS or s["t"] != s["t"]:
        return "too few to judge"
    for d, label in ((sign, "effective"), (-sign, "reverse-effective")):
        share = (s["pos"] if d > 0 else s["neg"]) / s["n"]
        if d * s["t"] >= thr and share >= MIN_SHARE and d * s["first"] > 0 and d * s["second"] > 0:
            return label
    return "not effective"


def verdict_b(s: dict, thr: float) -> str:
    if s["n"] < MIN_QUARTERS or s["t"] != s["t"]:
        return "too few to judge"
    sign = 1 if s["mean"] > 0 else -1
    share = (s["pos"] if sign > 0 else s["neg"]) / s["n"]
    ok = abs(s["t"]) >= thr and share >= MIN_SHARE and sign * s["first"] > 0 and sign * s["second"] > 0
    return "information beyond the prior move" if ok else "none"


def roll_within(ev: np.ndarray, spans: list[tuple[int, int]], k: int) -> np.ndarray:
    out = np.zeros_like(ev)
    for j, (lo, hi) in enumerate(spans):
        if hi - lo > 1:
            out[lo:hi, j] = np.roll(ev[lo:hi, j], k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    t0 = time.time()
    prices = load_broad()
    sample = draw_sample(prices)
    codes = sample[:3] if args.smoke else sample
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(c, prices[c]) for c in codes if not (CACHE_DIR / f"{c}.parquet").exists()]
    print(f"loaded {len(prices)} broad stocks in {time.time() - t0:.0f}s; "
          f"replay {len(jobs)} of {len(codes)} sample stocks", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, status in enumerate(pool.map(replay, jobs), 1):
            if i % 10 == 0 or args.smoke:
                print(f"  {i}/{len(jobs)} {status}  {time.time() - t1:.0f}s", flush=True)

    flags = flag_names()
    close = pd.DataFrame({s: p["close"] for s, p in prices.items()}).sort_index()
    days = close.index[close.index >= SIGNAL_START]

    events = {f: np.zeros((len(days), len(codes)), dtype=bool) for f in flags}
    visible_share = {f: [] for f in flags}
    spans = []
    for j, code in enumerate(codes):
        rep = pd.read_parquet(CACHE_DIR / f"{code}.parquet")
        pos = days.get_indexer(rep.index)
        if (pos < 0).any():
            raise RuntimeError(f"{code}: replay dates outside the calendar")
        spans.append((int(pos[0]), int(pos[-1]) + 1) if len(pos) else (0, 0))
        for f in flags:
            v = rep[f"v_{f}"].to_numpy(bool)
            events[f][pos, j] = onsets(v)
            visible_share[f].append(float(v.mean()) if len(v) else np.nan)
    if args.smoke:
        print(f"replay sessions per stock: {[hi - lo for lo, hi in spans]}")
        for f in flags:
            print(f"  {f[7:]:28s} visible {np.nanmean(visible_share[f]):6.2%}  events {int(events[f].sum())}")
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    ret = forward_returns(prices).reindex(close.index)
    pct_all = (ret.rank(axis=1, pct=True) - 0.5).loc[days]
    resid_all = residualize(pct_all, close)
    P = pct_all[codes].to_numpy(float)
    R = resid_all[codes].to_numpy(float)
    quarters = days.to_period("Q").to_numpy()
    rng = np.random.default_rng(SEED)
    ks = rng.integers(MIN_SHIFT, MAX_SHIFT + 1, size=DRAWS) * rng.choice([-1, 1], size=DRAWS)

    # ---- part A
    obs_a = {}
    for f in flags:
        s = summarize(quarter_means(daily_event_mean(P, events[f]), quarters))
        s.update(sign=expected_sign(f), events=int(events[f].sum()),
                 visible=float(np.nanmean(visible_share[f])))
        obs_a[f] = s
    null_a = []
    for i, k in enumerate(ks, 1):
        best = -np.inf
        for f in flags:
            s = summarize(quarter_means(daily_event_mean(P, roll_within(events[f], spans, int(k))), quarters))
            if s["n"] >= MIN_QUARTERS and s["t"] == s["t"]:
                best = max(best, expected_sign(f) * s["t"])
        null_a.append(best)
        if i % 50 == 0:
            print(f"  part A permutation {i}/{DRAWS}", flush=True)
    fin_a = [x for x in null_a if np.isfinite(x)]
    thr_a = float(np.quantile(fin_a, 1 - SIG))
    for f, s in obs_a.items():
        s["verdict"] = verdict_a(s, s["sign"], thr_a)

    # ---- part B
    bull = [f for f in flags if expected_sign(f) > 0]
    bear = [f for f in flags if expected_sign(f) < 0]
    items = {"H1_bullish": np.logical_or.reduce([events[f] for f in bull]),
             "H2_continuation_gap": events["DETECT_CONTINUATION_GAP"],
             "H3_bearish": np.logical_or.reduce([events[f] for f in bear])}
    p20_rank = (close / close.shift(20) - 1).rank(axis=1, pct=True).loc[days][codes].to_numpy(float)
    from qlib.data import D

    sp500 = set(D.list_instruments(D.instruments("sp500"), as_list=True))
    large = np.array([c in sp500 for c in codes])
    obs_b = {}
    for name, ev in items.items():
        ev_l = ev & large[None, :]
        obs_b[name] = {
            "resid": summarize(quarter_means(daily_event_mean(R, ev), quarters)),
            "raw": summarize(quarter_means(daily_event_mean(P, ev), quarters)),
            "events": int(ev.sum()),
            "p20_rank_median": float(np.nanmedian(p20_rank[ev])),
            "large_events": int(ev_l.sum()),
            "large_raw": summarize(quarter_means(daily_event_mean(P, ev_l), quarters)),
            "large_resid": summarize(quarter_means(daily_event_mean(R, ev_l), quarters)),
        }
    null_b = []
    for k in ks:
        best = 0.0
        for ev in items.values():
            s = summarize(quarter_means(daily_event_mean(R, roll_within(ev, spans, int(k))), quarters))
            if s["n"] >= MIN_QUARTERS and s["t"] == s["t"]:
                best = max(best, abs(s["t"]))
        null_b.append(best)
    thr_b = float(np.quantile(null_b, 1 - SIG))
    for e in obs_b.values():
        e["verdict"] = verdict_b(e["resid"], thr_b)

    OUTPUT.write_text(json.dumps({
        "sample": codes, "sp500_in_sample": int(large.sum()),
        "days": [str(days[0].date()), str(days[-1].date())], "draws": DRAWS,
        "part_a": {"threshold": thr_a, "null_median": float(np.median(fin_a)), "items": obs_a},
        "part_b": {"threshold": thr_b, "null_median": float(np.median(null_b)), "items": obs_b},
    }, indent=1, default=float), encoding="utf-8")

    def dir_t(s):
        return s["sign"] * s["t"] if s["t"] == s["t"] else float("-inf")

    print(f"\n[part A] threshold dir t >= {thr_a:+.2f} (null median {np.median(fin_a):+.2f}); "
          f"sample {len(codes)}, S&P 500 members {int(large.sum())}")
    print(f"  {'detector':28s} exp  events visible quarters  mean     dir t  same-dir  halves             verdict")
    for f in sorted(flags, key=lambda x: -dir_t(obs_a[x])):
        s = obs_a[f]
        same = s["pos"] if s["sign"] > 0 else s["neg"]
        print(f"  {f[7:]:28s} {'+' if s['sign'] > 0 else '-':>3s} {s['events']:6d} {s['visible']:6.1%} {s['n']:5d}"
              f"    {s['mean']:+.4f}  {dir_t(s):+6.2f}  {same:3d}/{s['n']:<3d}  "
              f"{s['first']:+.4f} / {s['second']:+.4f}  {s['verdict']}")
    print(f"\n[part B] threshold |t| >= {thr_b:.2f} (null median {np.median(null_b):.2f})")
    for name, e in obs_b.items():
        r, w = e["resid"], e["raw"]
        same = r["pos"] if r["mean"] > 0 else r["neg"]
        print(f"  {name:20s} events {e['events']:6d}  p20 rank median {e['p20_rank_median']:.2f}  "
              f"raw {w['mean']:+.4f} t {w['t']:+.2f}  | resid {r['mean']:+.4f} t {r['t']:+.2f}  "
              f"{same}/{r['n']}  halves {r['first']:+.4f} / {r['second']:+.4f}  {e['verdict']}")
        print(f"  {'':20s} S&P 500 members: events {e['large_events']}  raw {e['large_raw']['mean']:+.4f} "
              f"t {e['large_raw']['t']:+.2f}  resid {e['large_resid']['mean']:+.4f} t {e['large_resid']['t']:+.2f}"
              f"  | A-share {ASHARE_B[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
