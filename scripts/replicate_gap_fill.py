r"""Replicating the A-share gap-fill tests on US stocks: is an unfilled gap's edge resistance / support?

Why test this
-------------
2026-10-16 in the A-share repo (Macd-Qlib-Analyzer) the user saw GigaDevice stall 0.1 yuan short of a gap's
upper edge and asked whether gap fills mark resistance. Three A-share scripts followed:

  gap_fill_resistance.py (2019~2026, 299 random A-shares, every gap >= 0.5%, tolerance 0.5%):
    H1 first touch of a down gap's upper edge -> next 10 days underperform: residual -0.0141, dir t +1.72
       (threshold 2.58) -- fails; the raw t +3.35 is short-term reversal; rejected fills (close back below
       the edge, the GigaDevice case) residual +0.0024.
    H2 first touch of an up gap's lower edge -> outperform (support): residual -0.0265, the OPPOSITE way
       (dir t -3.88), concentrated in gaps <= 10 days old.
  gap_fill_large.py (2011~2019 independent sample, gaps >= 4% and >= 1 x ATR, 5 and 10 days): all four
    items fail (threshold 3.07); H1 5-day -0.0945 (t 2.40) on 163 events but the opposite sign on 2019~2026.
  gap_fill_stats.py (descriptive): small gaps fill like ordinary moves of the same distance; large UP gaps
    fill far more often than ordinary moves (5-day fill 40~46% vs 15~28%); down gaps do not.

The user asked (2026-10-17) to carry the A-share work to the US repo and to re-prove what needs proving,
naming gap fills. The US daily report has no gap or support / resistance feature, so this is a test only.
ledger check gap / support: no gap or level test in this ledger. New object for this repo.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share numbers above.
- This repo: short-term reversal is a third of the A-share size on broad (t 4.65) and absent on the S&P 500;
  pattern detectors fail; the prior-move control explains most of the A-share pattern results.
- Data shape only: us_data 2015-01-02 ~ 2026-10-09 (broad_pit series from 2016-01-04), fully adjusted prices (split and dividend gaps do not
  appear), broad_pit = 5,724 point-in-time members, 2,463 of them leave before 2026.
- No US gap number of any kind had been computed when this was committed. The --count-only smoke run
  (event counts, no returns) is recorded below.

Definitions (differences from the A-share scripts are marked *)
---------------------------------------------------------------
    Universe  * broad_pit point-in-time members (A-shares: a 2019 random sample incl. later delistings).
    Sample      300 members drawn with a fixed seed among those with >= 600 sessions of data.
    Sessions    open/high/low/close present and volume > 0.
    Gap         down: high[g] < low[g-1], edge = low[g-1]; up: low[g] > high[g-1], edge = high[g-1];
                size >= 0.5%. Large: size >= 4% and >= 1 x ATR (20-day mean true range before the gap,
                as a fraction of the previous close).
    Event       within 60 sessions of the gap, the first session whose high >= edge x (1 - 0.5%) (down gaps,
                H1) or whose low <= edge x (1 + 0.5%) (up gaps, H2); one event per stock-day; 10-session
                cooldown per stock. Signal days from 2016-01-01.
    Return    * close[t+10] / open[t+1] - 1, |r| > 200% masked (this repo's convention; no limit-up rule).
    Statistic * percentile of the 10-day return among broad_pit members that day, controlled for the past
                5/20/60-day return percentiles and their squares (daily cross-sectional OLS over members);
                residual -> day mean over events -> quarter mean (< 5 event days dropped) -> t.
    Halves    * 2016Q1 ~ 2021Q2 / 2021Q3 ~ (this repo's split).
    Threshold   event flags shifted circularly by one common k for all sample stocks, |k| in [130, 600]
                sessions (> 60-session gap window + 60-day past return + 10-day horizon), 200 draws;
                97.5th percentile of the per-draw max |t| over the four items. Two-sided because the
                A-share directions were mixed (H2 came out opposite to "support").

Pre-registered rules (written 2026-10-17, before any US gap return was computed)
---------------------------------------------------------------------------------
Family of 4: H1_all, H2_all, H1_large, H2_large. An item "has a direction" if all hold:
    1. |t| >= permutation threshold
    2. >= 60% of valid quarters share the sign of the mean
    3. both halves have the sign of the mean
    4. >= 8 valid quarters; fewer -> too few to judge
Reading: negative = underperform after the touch (H1: resistance; H2: falling back into an up gap is a risk,
the A-share 2019~2026 direction); positive = outperform (H2: support).

Reported only
-------------
- Raw percentile (no prior-move control); rejected fills (close back on the gap side of the edge);
  tolerance 0% and 1%; gap age <= 10 vs 11~60 sessions; event and stock counts.
- Descriptive fill rates: share of gaps filled (within the tolerance) within 1 / 5 / 20 / 60 sessions vs
  a baseline -- ordinary sessions of the same stock within +/-250 sessions moving the same distance in the
  same direction over the same window -- for all gaps and for gaps >= 4%.

Decided in advance
------------------
- No item has a direction -> gap edges are neither resistance nor support on US data either; the line is
  closed in both markets; nothing is added to the US report.
- H1 or H2 has a direction -> written into the ledger; whether the US report gets a gap note is the user's
  call (it would be a reference line, no score change), plus a forward review. A US-only result does not
  reopen the A-share line.

Smoke (--count-only, run while writing these rules; no returns read)
--------------------------------------------------------------------
broad_pit members with data 4,424; sample 300; sessions 2016-01-04 ~ 2026-10-09 (broad_pit data starts
2016, so the 60-day past return leaves the first quarter without residuals).
    H1_all    6,527 events (4,021 rejected fills), 44/44 valid quarters (tol 0%: 6,418; 1%: 6,665)
    H2_all    6,858 events (4,237 rejected), 43/44                          (6,666; 7,081)
    H1_large    409 events (230 rejected), 36/43                            (392; 424)
    H2_large    419 events (248 rejected), 35/43                            (405; 432)

Result (2026-10-17; 300 broad_pit names, 200 common-shift draws; threshold |t| >= 3.67, null median 1.97)
-------------------------------------------------------------------------------------------------------
**No item has a direction. Gap edges are neither resistance nor support on US data; the line is closed in
both markets and nothing is added to the US report.**
    H1_all    residual +0.0095  t +1.65  57% of 42 quarters same sign  halves +0.0049 / +0.0142  6,527 events
    H2_all    residual +0.0079  t +1.43  60% of 42                     halves +0.0024 / +0.0134  6,858
    H1_large  residual -0.0234  t -1.33  71% of 35                     halves -0.0365 / -0.0109    409
    H2_large  residual -0.0135  t -0.89  49% of 35                     halves -0.0153 / -0.0118    419
Reported only:
- Raw (no prior-move control): H1_all +0.0058 (t +0.97), H2_all +0.0057 (t +1.06) -- unlike A-shares, the raw
  number is not negative: there is little short-term reversal in this sample to masquerade as resistance.
  H1_large raw -0.0370 (t -2.09) shrinks to -0.0234 after the control.
- Rejected fills (the GigaDevice case): H1_all +0.0044 (t +0.76), H1_large -0.0066 (t -0.22) -- no resistance.
- The A-share lead "falling back into a fresh up gap underperforms" does not replicate: H2_all gaps <= 10
  sessions old +0.0052 (t +0.91); H2_large <= 10 sessions -0.0255 (t -1.27, 16 quarters).
- Tolerance 0% / 1% changes nothing (all |t| < 1.8).
- Descriptive fill rates (fill / same-distance ordinary moves): all gaps within 5 sessions, down 55.1% / 48.1%,
  up 52.4% / 48.2%; gaps >= 4% within 5 sessions, down 23.7% / 15.3%, up 27.4% / 17.5%. Large gaps fill more
  often than ordinary moves in both directions here (A-shares: mainly up gaps, and more strongly: 40~46% vs
  15~28%). Description only.

Usage (qlib; run as a file)
---------------------------
    .venv/Scripts/python scripts/replicate_gap_fill.py --count-only
    .venv/Scripts/python scripts/replicate_gap_fill.py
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

from skill_eval import (  # noqa: E402
    HALF_SPLIT,
    MAX_ABS_RETURN,
    MIN_EVENT_DAYS,
    MIN_QUARTER_SHARE,
    N_PERMUTATIONS,
    QLIB_DATA_DIR,
    daily_event_mean,
)

OUTPUT = REPO / "docs" / "replicate_gap_fill.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2016-01-01")
HORIZON = 10
SAMPLE_N, SEED = 300, 20261017
MIN_SESSIONS = 600
MIN_GAP, LARGE_GAP, LARGE_ATR = 0.005, 0.04, 1.0
TOL, MAX_AGE, COOLDOWN = 0.005, 60, 10
MIN_SHIFT, MAX_SHIFT = 130, 600
SIGNIFICANCE = 0.025
MIN_QUARTERS = 8
ITEMS = {"H1_all": ("H1", False), "H2_all": ("H2", False), "H1_large": ("H1", True), "H2_large": ("H2", True)}
FILL_WINDOWS = (1, 5, 20, 60)
BASE_WINDOW = 250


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
    wide = {f: frame[f].unstack(level=0).sort_index() for f in frame.columns}
    dates = wide["close"].index
    member = pd.DataFrame(False, index=dates, columns=wide["close"].columns)
    for sym, ranges in spans.items():
        if sym not in member.columns:
            continue
        for a, b in ranges:
            member.loc[(dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)), sym] = True
    valid = wide["close"].notna() & wide["open"].notna() & (wide["volume"] > 0)
    wide["member"] = member & valid
    return wide


def residual_and_pct(w: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    close, open_, member = w["close"], w["open"], w["member"]
    ret = close.shift(-HORIZON) / open_.shift(-1) - 1
    ret = ret.where(ret.abs() <= MAX_ABS_RETURN).where(member)
    pct = ret.rank(axis=1, pct=True)
    ranks = {}
    for p in (5, 20, 60):
        past = (close / close.shift(p) - 1).where(member)
        ranks[p] = past.rank(axis=1, pct=True) - 0.5
    resid = np.full(pct.shape, np.nan)
    pv = pct.to_numpy()
    rk = {p: r.to_numpy() for p, r in ranks.items()}
    for i in range(pv.shape[0]):
        y = pv[i]
        cols = [np.ones_like(y)]
        for p in (5, 20, 60):
            cols += [rk[p][i], rk[p][i] ** 2]
        X = np.column_stack(cols)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if ok.sum() < X.shape[1] + 30:
            continue
        beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        resid[i, ok] = y[ok] - X[ok] @ beta
    return pd.DataFrame(resid, index=pct.index, columns=pct.columns), pct - 0.5


# ---------------------------------------------------------------- events (mirror of the A-share definitions)

def gap_events(h: np.ndarray, l: np.ndarray, c: np.ndarray, tol: float, large: bool) -> dict[str, np.ndarray]:
    n = len(c)
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.fmax(np.fmax(h - l, np.abs(h - prev_c)), np.abs(l - prev_c))
    atr = pd.Series(tr).shift(1).rolling(20).mean().to_numpy() / prev_c
    hits: dict[str, dict[int, tuple[bool, int]]] = {"H1": {}, "H2": {}}
    for g in range(1, n):
        for key in ("H1", "H2"):
            if key == "H1":
                if not h[g] < l[g - 1]:
                    continue
                size, edge = (l[g - 1] - h[g]) / l[g - 1], l[g - 1]
            else:
                if not l[g] > h[g - 1]:
                    continue
                size, edge = (l[g] - h[g - 1]) / h[g - 1], h[g - 1]
            if size < MIN_GAP:
                continue
            if large and (size < LARGE_GAP or not np.isfinite(atr[g]) or size < LARGE_ATR * atr[g]):
                continue
            for t in range(g + 1, min(g + MAX_AGE, n - 1) + 1):
                reached = h[t] >= edge * (1 - tol) if key == "H1" else l[t] <= edge * (1 + tol)
                if reached:
                    rejected = c[t] < edge if key == "H1" else c[t] > edge
                    prev = hits[key].get(t)
                    hits[key][t] = (rejected if prev is None else (prev[0] or rejected), t - g)
                    break
    out: dict[str, np.ndarray] = {}
    for key, d in hits.items():
        ev, rej, age = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
        last = -10 ** 9
        for t in sorted(d):
            if t - last > COOLDOWN:
                ev[t], rej[t], age[t] = True, d[t][0], d[t][1]
                last = t
        out[key], out[f"{key}_rej"], out[f"{key}_age"] = ev, rej, age
    return out


def sample_symbols(w: dict) -> list[str]:
    counts = w["member"].sum()
    eligible = sorted(counts[counts >= MIN_SESSIONS].index)
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(eligible, size=min(SAMPLE_N, len(eligible)), replace=False).tolist())


def build_events(w: dict, symbols: list[str]) -> dict[str, np.ndarray]:
    dates = w["close"].index
    keys = [f"{item}@{tol}" for item in ITEMS for tol in (0.0, TOL, 0.01)]
    out = {k: np.zeros((len(dates), len(symbols)), bool) for k in keys}
    for k in list(ITEMS):
        out[f"{k}_rej"] = np.zeros((len(dates), len(symbols)), bool)
        out[f"{k}_age"] = np.full((len(dates), len(symbols)), np.nan)
    for j, sym in enumerate(symbols):
        rows = np.flatnonzero(w["member"][sym].to_numpy() | (w["close"][sym].notna() & (w["volume"][sym] > 0)).to_numpy())
        if len(rows) < 120:
            continue
        h, l, c = (w[f][sym].to_numpy()[rows] for f in ("high", "low", "close"))
        for item, (key, large) in ITEMS.items():
            for tol in (0.0, TOL, 0.01):
                ev = gap_events(h, l, c, tol, large)
                out[f"{item}@{tol}"][rows, j] = ev[key]
                if tol == TOL:
                    out[f"{item}_rej"][rows, j] = ev[f"{key}_rej"]
                    out[f"{item}_age"][rows, j] = ev[f"{key}_age"]
    keep = (dates >= SIGNAL_START)[:, None]
    for k in out:
        if out[k].dtype == bool:
            out[k] &= keep
    return out


# ---------------------------------------------------------------- statistics

def quarter_means(daily: pd.Series) -> pd.Series:
    daily = daily.dropna()
    if daily.empty:
        return daily
    g = daily.groupby(daily.index.to_period("Q"))
    return g.mean()[g.size() >= MIN_EVENT_DAYS]


def stat(values: np.ndarray, events: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    q = quarter_means(pd.Series(daily_event_mean(values, events), index=dates))
    n = len(q)
    if n < 3:
        return {"n_q": n, "t": None, "events": int(events.sum())}
    mean, sd = float(q.mean()), float(q.std(ddof=1))
    t = mean / (sd / np.sqrt(n)) if sd > 0 else None
    sign = 1 if mean > 0 else -1
    first = q[q.index.start_time < HALF_SPLIT]
    second = q[q.index.start_time >= HALF_SPLIT]
    return {"mean": mean, "t": t, "n_q": n, "share_same_sign": float(((q * sign) > 0).mean()),
            "first": float(first.mean()) if len(first) else None,
            "second": float(second.mean()) if len(second) else None, "events": int(events.sum())}


def verdict(s: dict, threshold: float) -> str:
    if s.get("t") is None or s["n_q"] < MIN_QUARTERS:
        return "too few to judge"
    sign = np.sign(s["mean"])
    ok = (abs(s["t"]) >= threshold and s["share_same_sign"] >= MIN_QUARTER_SHARE
          and s["first"] is not None and s["second"] is not None
          and np.sign(s["first"]) == sign and np.sign(s["second"]) == sign)
    if not ok:
        return "no direction"
    return "underperform after touch" if sign < 0 else "outperform after touch"


def abs_t_shifted(values: np.ndarray, events: np.ndarray, dates: pd.DatetimeIndex, k: int) -> float:
    s = stat(values, np.roll(events, k, axis=0), dates)
    return abs(s["t"]) if s.get("t") is not None and s["n_q"] >= MIN_QUARTERS else 0.0


def fill_table(w: dict, symbols: list[str], min_size: float) -> list[dict]:
    """Descriptive: gap fill rate vs ordinary moves of the same distance (gap_fill_stats.py mirror)."""
    rows = []
    for sym in symbols:
        s = w["close"][sym].notna() & (w["volume"][sym] > 0)
        idx = np.flatnonzero(s.to_numpy())
        if len(idx) < 300:
            continue
        h, l, c = (w[f][sym].to_numpy()[idx] for f in ("high", "low", "close"))
        n = len(c)
        fmax = {k: np.array([h[i + 1:i + 1 + k].max() / c[i] - 1 if i + k < n else np.nan for i in range(n)])
                for k in FILL_WINDOWS}
        fmin = {k: np.array([1 - l[i + 1:i + 1 + k].min() / c[i] if i + k < n else np.nan for i in range(n)])
                for k in FILL_WINDOWS}
        for g in range(1, n):
            for direction in ("down", "up"):
                if direction == "down" and h[g] < l[g - 1]:
                    size, edge = (l[g - 1] - h[g]) / l[g - 1], l[g - 1]
                    dist = edge / c[g] - 1
                elif direction == "up" and l[g] > h[g - 1]:
                    size, edge = (l[g] - h[g - 1]) / h[g - 1], h[g - 1]
                    dist = 1 - edge / c[g]
                else:
                    continue
                if size < max(MIN_GAP, min_size):
                    continue
                lo, hi = max(0, g - BASE_WINDOW), min(n, g + BASE_WINDOW + 1)
                rec = {"direction": direction, "left": n - 1 - g}
                hit = (np.nonzero(h[g + 1:] >= edge * (1 - TOL))[0] if direction == "down"
                       else np.nonzero(l[g + 1:] <= edge * (1 + TOL))[0])
                rec["days"] = int(hit[0]) + 1 if len(hit) else None
                need = (1 + dist) * (1 - TOL) - 1 if direction == "down" else 1 - (1 - dist) * (1 + TOL)
                for k in FILL_WINDOWS:
                    arr = (fmax if direction == "down" else fmin)[k][lo:hi]
                    arr = np.delete(arr, g - lo)
                    arr = arr[np.isfinite(arr)]
                    rec[f"base{k}"] = float((arr >= need).mean()) if len(arr) else np.nan
                rows.append(rec)
    df = pd.DataFrame(rows)
    out = []
    for direction in ("down", "up"):
        g = df[df["direction"] == direction]
        for k in FILL_WINDOWS:
            gk = g[g["left"] >= k]
            filled = gk["days"].notna() & (gk["days"] <= k)
            out.append({"direction": direction, "min_size": min_size, "window": k, "gaps": int(len(gk)),
                        "fill_rate": float(filled.mean()), "baseline": float(gk[f"base{k}"].mean())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()

    w = load()
    dates = w["close"].index
    symbols = sample_symbols(w)
    events = build_events(w, symbols)
    if args.count_only:
        print(f"broad_pit {w['member'].any().sum()} members; sample {len(symbols)}; sessions {len(dates)} "
              f"({dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d})")
        for item in ITEMS:
            ev = events[f"{item}@{TOL}"]
            q = pd.Series(ev.sum(axis=1), index=dates)
            q = q[q > 0].groupby(q[q > 0].index.to_period("Q")).size()
            print(f"  {item:9s} events {int(ev.sum()):6d}  rejected {int(events[f'{item}_rej'].sum()):6d}  "
                  f"quarters with >= {MIN_EVENT_DAYS} event days {int((q >= MIN_EVENT_DAYS).sum())}/{len(q)}"
                  f"  (tol 0%: {int(events[f'{item}@0.0'].sum())}, 1%: {int(events[f'{item}@0.01'].sum())})")
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the verdict is made once. Read the file.")
        return 1

    resid_df, raw_df = residual_and_pct(w)
    resid = resid_df[symbols].to_numpy()
    raw = raw_df[symbols].to_numpy()
    observed = {item: stat(resid, events[f"{item}@{TOL}"], dates) for item in ITEMS}

    rng = np.random.default_rng(SEED)
    ks = rng.choice(np.concatenate([np.arange(MIN_SHIFT, MAX_SHIFT), -np.arange(MIN_SHIFT, MAX_SHIFT)]),
                    size=N_PERMUTATIONS, replace=False)
    null = []
    for i, k in enumerate(ks, 1):
        null.append(max(abs_t_shifted(resid, events[f"{item}@{TOL}"], dates, int(k)) for item in ITEMS))
        if i % 25 == 0:
            print(f"  permutation {i}/{len(ks)}", flush=True)
    threshold = float(np.quantile(null, 1 - SIGNIFICANCE))
    verdicts = {item: verdict(s, threshold) for item, s in observed.items()}

    reported = {}
    for item in ITEMS:
        ev = events[f"{item}@{TOL}"]
        rej = events[f"{item}_rej"]
        age = events[f"{item}_age"]
        reported[item] = {
            "raw": stat(raw, ev, dates),
            "rejected_resid": stat(resid, ev & rej, dates),
            "accepted_resid": stat(resid, ev & ~rej, dates),
            "age_le10_resid": stat(resid, ev & (age <= 10), dates),
            "age_gt10_resid": stat(resid, ev & (age > 10), dates),
            "tol0_resid": stat(resid, events[f"{item}@0.0"], dates),
            "tol1_resid": stat(resid, events[f"{item}@0.01"], dates),
        }
    fills = fill_table(w, symbols, 0.0) + fill_table(w, symbols, LARGE_GAP)
    OUTPUT.write_text(json.dumps({"threshold": threshold, "null_median": float(np.median(null)),
                                  "observed": observed, "verdicts": verdicts, "reported": reported,
                                  "fill_rates": fills}, indent=1, default=float), encoding="utf-8")
    print(f"\npermutation threshold |t| = {threshold:.2f}, null median {np.median(null):.2f}")
    for item, s in observed.items():
        t = "n/a" if s.get("t") is None else f"{s['t']:+.2f}"
        print(f"  {item:9s} resid {s.get('mean', float('nan')):+.4f}  t {t}  same-sign {s.get('share_same_sign', 0):.0%} "
              f"of {s['n_q']} q  halves {s.get('first')} / {s.get('second')}  events {s['events']}  -> {verdicts[item]}")
    print("\n[reported only]")
    for item, d in reported.items():
        for name, s in d.items():
            t = "n/a" if s.get("t") is None else f"{s['t']:+.2f}"
            print(f"  {item:9s} {name:15s} mean {s.get('mean', float('nan')):+.4f}  t {t}  q {s['n_q']}  events {s['events']}")
    print("\n[descriptive fill rates: fill / baseline]")
    for r in fills:
        print(f"  {r['direction']:4s} size>={r['min_size']:.0%} within {r['window']:2d}: {r['gaps']:6d} gaps  "
              f"{r['fill_rate']:.1%} / {r['baseline']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
