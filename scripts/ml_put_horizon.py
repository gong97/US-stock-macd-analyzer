r"""Does the ML bottom-10 list still lag at option horizons (21 / 42 sessions), and which put strikes it paid for.

Why test this / what came before
--------------------------------
2026-10-07: the user plans to buy 30-60 day puts on a name from the daily
report's "Small/Mid-Cap ML Bottom 10" (us_ml_publish.bottom_list) and asked
whether the model can pick the strike that pays most. It cannot as it stands:
the model ranks names on a 10-session label and says nothing about how far a
name falls in absolute terms, or over 21-42 sessions, which is where a 30-60
day option lives. Two questions follow, in order:

  A. Is there any information left at 21 and 42 sessions? (a test, below)
  B. Given the realised moves of past bottom-10 names, what would each strike
     have needed the option to cost to break even? (a description, below)

Only A decides anything. B is what a strike tool would be built from if A
passes.

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- 10-session bottom-10 (over $10, adjusted-price filter), 2025-01 ~ 2026-08,
  one model trained to 2024 (docs/ml_picklist_design.json cache, 75 weeks):
  percentile -0.183, t -9.32, 16% of weeks above the median, halves -0.195 /
  -0.172, about -9.3% against the median. Bottom 20 -0.1404 (t -8.03),
  bottom decile -0.0417 (t -3.26), top 20 at the median, weekly turnover 76%.
- Rank IC delay decay k = 0..5 on the same predictions (same JSON).
- Walk-forward on broad_pit, 9 windows 2022-01 ~ 2026-06 (pit-universe-retest,
  docs/walkforward_pit_broad_vs_sp500.json): Rank IC +0.0589, t 5.80, 9/9 on
  broad_pit; halves of the period 0.0825 / 0.0400.
- An illustrative Black-Scholes cost (45 days, 60% vol, at the money: about
  8.4% of the price), not computed from any data.
Nothing at a horizon longer than 10 sessions has been computed, and no put
payoff on any historical list.

Definitions
-----------
    Predictions  the registered walk-forward exactly (section 3 of
                 docs/research-workflow.md): broad_pit, Alpha158US, label
                 close[t+10]/open[t+1]-1, CSRankNorm, 60 fixed trees, expanding
                 windows from 2016-01-01, first train end 2021-12-31, 6-month
                 steps, 30-day embargo, last test end 2026-08-11 -> 9 windows,
                 test days 2022-01-30 ~ 2026-06-30. Each window's test-segment
                 predictions are kept (us_walk_forward.py discards them).
    List day d   the last session of each calendar week with predictions.
    Raw close    the qlib close is split- and dividend-adjusted (yfinance
                 auto_adjust), so a later reverse split lifts a collapsed
                 stock's past price over any floor (FFAI, DFNS). Raw close at d
                 = adjusted close x the product of yfinance split ratios dated
                 after d. Dividend adjustment is not undone (raw is understated
                 by the yield since d: a slightly stricter floor). Names whose
                 split history cannot be fetched are treated as unsplit and
                 counted.
    Universe U   as us_ml_publish.run on day d: broad_pit members on d, outside
                 today's S&P 500 (instruments/sp500.txt), raw close >= $5.
    List         us_ml_publish.bottom_list: among U with raw close >= $10, the 10
                 lowest scores.
    Return       r_H = close[d+H] / open[d+1] - 1 (adjusted prices, which
                 handle splits inside the hold), |r| > 200% masked. A name with
                 no close at d+H is dropped from that week.
    Statistic    per list: mean within-week percentile of the listed names' r_H
                 among all of U with r_H, minus 0.5 (zero point 0 by
                 construction); weeks with < 500 names in U or < 5 listed names
                 with r_H are dropped. t across weeks: Newey-West (Bartlett)
                 with lag ceil(H/5), since weekly lists overlap H/5 weeks.
                 Halves: first and second half of the weeks in date order.

Pre-registered criteria (written 2026-10-07, before any prediction was saved or any horizon > 10 computed)
----------------------------------------------------------------------------------------------------------
Family of 2, one item per horizon: ml-avoid-h21 (H = 21), ml-avoid-h42 (H = 42).
Holm on the directional t (-t), one-sided a = 0.025: the larger needs 2.24,
the other 1.96, stop at the first failure. An item passes when ALL hold:
  1. mean < 0 and directional t >= its Holm threshold;
  2. >= 60% of weeks negative;
  3. both halves negative.

Reported but not used to decide
-------------------------------
- H = 10 through the same pipeline: the positive control. The 2025-2026 weeks
  should come close to the -0.183 already seen; if the whole pipeline gives a
  number near zero at H = 10, the A verdicts are not read until that is
  explained.
- Mean return of the list minus the median of U, and the list's raw mean return.
- Part B, puts, per H in (21, 42) and moneyness m = K/S0 in (1.00, 0.95, 0.90,
  0.85, 0.80): S0 = open[d+1], payoff max(m - close[d+H]/S0, 0), cost =
  Black-Scholes put at volatility x * RV60 (annualised std of the 60 daily log
  returns to d, >= 40 required), T = H/252, r = 0. Break-even multiple x* =
  the x at which the mean over weeks of the list's mean cost equals the mean
  over weeks of its mean payoff: a put on these names, bought at implied vol
  below x* * RV, would on average have paid. Same for the pool (all of U over
  $10), so x*(list) - x*(pool) is what the model adds over buying puts on
  random small caps. Week-block bootstrap (block ceil(H/5)+1 weeks, 1000
  draws) gives 95% intervals. Also: hit rate P(S_H < K), mean payoff, payoff
  over cost at x = 1.0 / 1.25 / 1.5, x* by calendar year, quantiles of r_H,
  and the standardised move z = ln(S_H/S0) / (RV60 sqrt(T)) by quantile.
Biases, stated before running: broad_pit holds only names listed today, so a
name that collapsed and delisted is missing -- that understates both the lag
in A and put payoffs in B (conservative for this question). Option prices are
not observed: the break-even multiple is to be compared with live IV / RV, and
spreads come on top.

Amendment (2026-10-07, before the real predictions existed)
-----------------------------------------------------------
A dry run with scores shuffled within each day (2025-01 ~ 2026-08 cache,
so no information about the signal) gave the random "list" -0.0145 / -0.0211
/ -0.0116 at H = 10 / 21 / 42 (t -1.4 to -1.7): the list is drawn from names
over $10, the percentile is taken among all of U over $5, and the two need
not share a centre (section 4.3: measure where a statistic sits for random
samples). The statistic becomes: the listed names' mean percentile minus the
mean percentile of the whole pool over $10 (the names the list is drawn
from) that week. Its zero point is 0 for any list drawn at random from the
pool. Criteria, Holm thresholds and the rest are unchanged; the old
"minus 0.5" version is reported, not used to decide. The positive control
compares the old version with -0.183 (which was measured that way).

Second amendment, same sitting, still before the real predictions: 20
shuffle seeds on that cache put the random list's mean near zero (-0.003 /
-0.003 / -0.002, so the zero point holds) but the Newey-West t wider than a
normal (sd 1.13 / 1.09 / 1.25), with one seed at t -3.75 for H = 42: with
H/5 weeks of overlap and few independent periods, the normal thresholds are
too loose. The threshold therefore comes from a permutation, the workflow's
common-shift null: each week's actual list is scored on the returns of the
week k later (circular over the weeks, one k for all weeks, |k| >= 21 weeks
> the 60-session feature lookback + the 42-session horizon), every such k
once. Per k the directional t of both horizons; the family threshold is the
97.5th percentile of their max, and never below 2.24. Both items are read
against it (it replaces Holm; the family max already covers two items).
Keeping each week's real list keeps its persistence and clustering, which a
within-day shuffle would remove (that null is listed, not used). Criteria
2 and 3 are unchanged.

Decided in advance
------------------
- At least one item passes -> build a strike screen (separate script, its own
  commit, not in the daily email unless the user asks): for each current
  bottom-10 name, the listed expiries 21-42 sessions out, each strike's
  ask-implied vol / RV60 against the historical x* at that moneyness and
  horizon (with its bootstrap interval), and the expected payoff over ask from
  the passing horizon's empirical z distribution scaled by the name's RV60.
  The strike with the highest expected payoff over ask is shown as the
  historical best, with the interval -- never as a recommendation.
  Forward-review the passing horizon(s) the way ml-avoid-forward reviews H = 10.
- Both fail -> the line closes: the model has no measurable information at
  option horizons, and a put on a listed name is a put on a generic small cap.
  No strike tool. Part B is still reported, for the pool.
- Positive control near zero -> nothing is read; find the bug first.

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\ml_put_horizon.py --train          # ~90 min, caches predictions
    .\.venv\Scripts\python.exe scripts\ml_put_horizon.py --fetch-splits   # yfinance split history
    .\.venv\Scripts\python.exe scripts\ml_put_horizon.py                  # analysis
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ml_put_horizon")

QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "us_data_pit"
RESEARCH = Path.home() / ".qlib" / "research"
PRED_CACHE = RESEARCH / "ml_put_horizon_preds.parquet"
SPLIT_CACHE = RESEARCH / "ml_put_horizon_splits.json"
OUT = REPO / "docs" / "ml_put_horizon.json"

MARKET = "broad_pit"
TRAIN_START = "2016-01-01"
FIRST_TRAIN_END = "2021-12-31"
LAST_TEST_END = "2026-08-11"
STEP_MONTHS = 6
EMBARGO_DAYS = 30

MIN_CLOSE = 5.0          # us_ml_publish.MIN_LAST_CLOSE
LIST_MIN_CLOSE = 10.0    # us_ml_publish.LIST_MIN_CLOSE
LIST_SIZE = 10           # us_ml_publish.LIST_SIZE
MAX_ABS_RETURN = 2.0
MIN_UNIVERSE = 500
MIN_LISTED = 5
TESTED = (21, 42)
CONTROL = 10
MONEYNESS = (1.00, 0.95, 0.90, 0.85, 0.80)
RV_DAYS, RV_MIN = 60, 40
MIN_THRESHOLD = 2.2414
K_MIN_WEEKS = 21
BOOT = 1000
X_GRID = np.round(np.arange(0.02, 6.0001, 0.01), 2)


# --------------------------------------------------------------------------- data

def train() -> pd.Series:
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    from us_qlib_handler import MAX_ABS_LABEL, Alpha158US
    from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity
    from us_train_qlib_model import set_seeds
    from us_walk_forward import build_windows

    windows = build_windows(FIRST_TRAIN_END, LAST_TEST_END, STEP_MONTHS, EMBARGO_DAYS, TRAIN_START)
    logger.info("%d windows", len(windows))
    parts = []
    for w in windows:
        set_seeds()
        (tr0, tr1), (te0, te1) = w["train"], w["test"]
        logger.info("window %d train %s..%s test %s..%s", w["index"], tr0, tr1, te0, te1)
        handler = Alpha158US(
            start_time=tr0, end_time=te1, fit_start_time=tr0, fit_end_time=tr1,
            instruments=MARKET, label_horizon=10, label_mode="return",
            learn_processors=[
                {"class": "MaskExtremeLabel", "module_path": "us_qlib_handler", "kwargs": {"max_abs": MAX_ABS_LABEL}},
                {"class": "DropnaLabel"},
                {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
            ],
        )
        dataset = DatasetH(handler=handler, segments={"train": (tr0, tr1), "test": (te0, te1)})
        model = LGBModel(**LGB_PARAMS)
        fit_fixed_capacity(model, dataset, DEFAULT_FIXED_TREES)
        pred = model.predict(dataset, segment="test")
        parts.append(pred.to_frame("score").assign(window=w["index"]))
        logger.info("window %d: %d predictions", w["index"], len(pred))
    out = pd.concat(parts)
    RESEARCH.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRED_CACHE)
    logger.info("cached %d predictions to %s", len(out), PRED_CACHE)
    return out["score"]


def fetch_splits(symbols: list[str]) -> dict:
    """yfinance split ratios dated 2022 onward, per symbol; failures listed."""
    import yfinance as yf

    splits: dict[str, list[tuple[str, float]]] = {}
    failed: list[str] = []
    batch = 100
    for i in range(0, len(symbols), batch):
        chunk = symbols[i:i + batch]
        df = yf.download(chunk, start="2022-01-01", actions=True, auto_adjust=True,
                         progress=False, group_by="ticker", threads=True)
        for s in chunk:
            try:
                sub = df[s] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                failed.append(s)
                continue
            if sub["Close"].dropna().empty:
                failed.append(s)
                continue
            sp = sub["Stock Splits"].fillna(0)
            sp = sp[sp > 0]
            if len(sp):
                splits[s] = [(str(pd.Timestamp(d).date()), float(v)) for d, v in sp.items()]
        logger.info("splits: %d/%d symbols, %d with splits, %d failed",
                    min(i + batch, len(symbols)), len(symbols), len(splits), len(failed))
    payload = {"splits": splits, "failed": failed, "symbols": len(symbols)}
    RESEARCH.mkdir(parents=True, exist_ok=True)
    SPLIT_CACHE.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return payload


def membership(day_index: pd.DatetimeIndex) -> pd.DataFrame:
    """[datetime x symbol] boolean: broad_pit member on each day."""
    spans: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for line in (QLIB_DIR / "instruments" / f"{MARKET}.txt").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) == 3:
            spans.setdefault(p[0], []).append((pd.Timestamp(p[1]), pd.Timestamp(p[2])))
    out = pd.DataFrame(False, index=day_index, columns=sorted(spans))
    for s, ss in spans.items():
        for a, b in ss:
            out.loc[(day_index >= a) & (day_index <= b), s] = True
    return out


def raw_factor(adj_index: pd.DatetimeIndex, columns: list[str], splits: dict) -> pd.DataFrame:
    """raw close = adjusted close x this: product of split ratios dated after each day."""
    f = pd.DataFrame(1.0, index=adj_index, columns=columns)
    for s, events in splits.items():
        if s not in f.columns:
            continue
        col = np.ones(len(adj_index))
        for d, ratio in events:
            col[adj_index < pd.Timestamp(d)] *= ratio
        f[s] = col
    return f


# --------------------------------------------------------------------------- stats

def nw_mean_t(x: np.ndarray, lag: int) -> float:
    """t of the mean with a Newey-West (Bartlett) variance (as scripts/replicate_insider.py)."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan")
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def norm_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return ndtr(x)


def bs_put(m: float, T: float, vol: np.ndarray) -> np.ndarray:
    """Black-Scholes put, S = 1, K = m, r = 0."""
    vol = np.maximum(vol, 1e-9)
    sd = vol * math.sqrt(T)
    d1 = (np.log(1 / m) + 0.5 * sd ** 2) / sd
    d2 = d1 - sd
    return m * norm_cdf(-d2) - norm_cdf(-d1)


def breakeven(payoff_w: np.ndarray, cost_w: np.ndarray) -> float:
    """x on X_GRID where the mean cost over weeks meets the mean payoff (cost rises with x)."""
    c = cost_w.mean(axis=0)
    p = payoff_w.mean()
    if p <= c[0]:
        return float(X_GRID[0])
    if p >= c[-1]:
        return float("inf")
    return float(np.interp(p, c, X_GRID))


def block_boot(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, size=math.ceil(n / block))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return idx[:n]


# --------------------------------------------------------------------------- analysis

def list_t(wk: dict, days: list, lists: list, h: int) -> float:
    """Directional NW t of (list percentile - pool percentile) when lists[j] is scored on days[j]."""
    x = []
    for d, listed in zip(days, lists):
        if h not in wk[d]:
            continue
        p, pool_pct = wk[d][h]
        got = [n for n in listed if n in p.index]
        if len(got) >= MIN_LISTED:
            x.append(float(p[got].mean()) - pool_pct)
    return -nw_mean_t(np.array(x), math.ceil(h / 5)) if len(x) > 10 else float("nan")


def common_shift_null(wk: dict) -> dict:
    """Each week's real list scored k weeks later (circular, one k for all), every |k| >= K_MIN_WEEKS."""
    days = sorted(wk)
    n = len(days)
    lists = [wk[d]["listed"] for d in days]
    fam = []
    for k in range(K_MIN_WEEKS, n - K_MIN_WEEKS + 1):
        shifted = [lists[(j - k) % n] for j in range(n)]
        ts = [list_t(wk, days, shifted, h) for h in TESTED]
        fam.append(np.nanmax(ts))
    fam = np.array(fam)
    out = {"draws": int(len(fam)), "weeks": n, "k_min_weeks": K_MIN_WEEKS,
           "threshold_97_5": round(float(np.nanquantile(fam, 0.975)), 2),
           "median": round(float(np.nanmedian(fam)), 2), "max": round(float(np.nanmax(fam)), 2)}
    logger.info("common-shift null: %s", out)
    return out


def analyse() -> int:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    if not PRED_CACHE.exists() or not SPLIT_CACHE.exists():
        logger.error("run --train and --fetch-splits first")
        return 1
    qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
    pred = pd.read_parquet(PRED_CACHE)["score"]
    scores = pred.unstack("instrument")
    scores.index = pd.to_datetime(scores.index)
    split_info = json.loads(SPLIT_CACHE.read_text(encoding="utf-8"))

    start = (scores.index[0] - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    raw = D.features(list(scores.columns), ["$open", "$close"], start_time=start)
    o = raw["$open"].unstack("instrument")
    c = raw["$close"].unstack("instrument")
    for f in (o, c):
        f.index = pd.to_datetime(f.index)
    o, c = o.reindex(columns=scores.columns), c.reindex(columns=scores.columns)

    raw_close = c * raw_factor(c.index, list(c.columns), split_info["splits"])
    logret = np.log(c / c.shift(1))
    rv = logret.rolling(RV_DAYS, min_periods=RV_MIN).std() * math.sqrt(252)

    weeks = scores.index.to_series().groupby(scores.index.to_period("W")).max()
    list_days = pd.DatetimeIndex(weeks.values)
    member = membership(list_days).reindex(columns=scores.columns, fill_value=False)
    sp500 = {l.split("\t")[0] for l in (QLIB_DIR / "instruments" / "sp500.txt").read_text(encoding="utf-8").splitlines() if l}

    pos = {d: i for i, d in enumerate(c.index)}
    horizons = (CONTROL, *TESTED)
    rows = {h: [] for h in horizons}
    put_rows = {h: [] for h in TESTED}
    wk: dict[pd.Timestamp, dict] = {}   # per list day: the list and, per tested H, pool percentiles
    for d in list_days:
        i = pos[d]
        s = scores.loc[d].dropna()
        s = s[[x for x in s.index if member.at[d, x] and x not in sp500]]
        rc = raw_close.loc[d, s.index]
        u = s[rc >= MIN_CLOSE]
        elig = u[rc[u.index] >= LIST_MIN_CLOSE]
        listed = list(elig.nsmallest(LIST_SIZE).index)
        if len(u) < MIN_UNIVERSE or i + max(horizons) >= len(c.index):
            continue
        s0 = o.iloc[i + 1][u.index]
        for h in horizons:
            r = (c.iloc[i + h][u.index] / s0 - 1)
            r = r[r.abs() <= MAX_ABS_RETURN].dropna()
            got = [x for x in listed if x in r.index]
            if len(r) < MIN_UNIVERSE or len(got) < MIN_LISTED:
                continue
            p = r.rank(pct=True) - 0.5
            pool_pct = float(p[[x for x in elig.index if x in r.index]].mean())
            if h in TESTED:
                wk.setdefault(d, {"listed": listed})[h] = (p[[x for x in elig.index if x in r.index]], pool_pct)
            rows[h].append({"date": d, "pct": float(p[got].mean()) - pool_pct,
                            "pct_minus_half": float(p[got].mean()), "pool_pct": pool_pct,
                            "ret": float(r[got].mean()), "ret_minus_median": float(r[got].mean() - r.median()),
                            "names": len(got)})
            if h in TESTED:
                sig = rv.loc[d, u.index]
                ok = r.index[sig[r.index].notna()]
                pool = [x for x in ok if x in elig.index]
                lst = [x for x in got if x in ok]
                if len(lst) >= MIN_LISTED:
                    put_rows[h].append({"date": d, "listed": (r[lst].values, sig[lst].values),
                                        "pool": (r[pool].values, sig[pool].values)})

    report: dict = {"config": {"market": MARKET, "windows_test": [str(scores.index[0].date()), str(scores.index[-1].date())],
                               "list_days": len(list_days), "split_symbols": split_info["symbols"],
                               "split_names_with_splits": len(split_info["splits"]),
                               "split_fetch_failed": len(split_info["failed"])}}

    # ---- A: the test
    tests = {}
    for h in horizons:
        df = pd.DataFrame(rows[h]).set_index("date")
        x = df["pct"].values
        half = len(x) // 2
        lag = math.ceil(h / 5)
        tests[h] = {
            "weeks": int(len(x)), "percentile_excess": round(float(x.mean()), 4),
            "nw_t": round(nw_mean_t(x, lag), 2), "nw_lag": lag,
            "weeks_negative": round(float((x < 0).mean()), 3),
            "halves": [round(float(x[:half].mean()), 4), round(float(x[half:].mean()), 4)],
            "mean_return": round(float(df["ret"].mean()), 4),
            "mean_return_minus_median": round(float(df["ret_minus_median"].mean()), 4),
            "by_year": {str(y): round(float(g["pct"].mean()), 4) for y, g in df.groupby(df.index.year)},
        }
        tests[h]["pct_minus_half"] = round(float(df["pct_minus_half"].mean()), 4)
        tests[h]["pool_zero_point"] = round(float(df["pool_pct"].mean()), 4)
        if h == CONTROL:
            late = df[df.index >= "2025-01-30"]["pct_minus_half"]
            tests[h]["control_2025_2026_minus_half"] = round(float(late.mean()), 4)
        logger.info("H=%d: %s", h, tests[h])

    null = common_shift_null(wk)
    thr = max(MIN_THRESHOLD, null["threshold_97_5"])
    report["A_null"] = null
    for h in TESTED:
        t = tests[h]
        dir_t = -t["nw_t"]
        t_ok = t["percentile_excess"] < 0 and dir_t >= thr
        t["threshold"] = round(thr, 2)
        t["directional_t"] = round(dir_t, 2)
        t["pass"] = bool(t_ok and t["weeks_negative"] >= 0.60 and all(v < 0 for v in t["halves"]))
    report["A_tests"] = {f"H{h}": tests[h] for h in horizons}

    # ---- B: puts
    rng = np.random.default_rng(20261007)
    puts = {}
    for h in TESTED:
        T = h / 252
        pr = put_rows[h]
        n = len(pr)
        block = math.ceil(h / 5) + 1
        boots = [block_boot(n, block, rng) for _ in range(BOOT)]
        years = np.array([r["date"].year for r in pr])
        out_h = {"weeks": n}
        for side in ("listed", "pool"):
            rets = [r[side][0] for r in pr]
            allr = np.concatenate(rets)
            z = np.concatenate([np.log1p(r[side][0]) / (r[side][1] * math.sqrt(T)) for r in pr])
            out_h[side] = {
                "names_per_week": round(float(np.mean([len(x) for x in rets])), 1),
                "return_quantiles": {q: round(float(np.quantile(allr, q)), 4) for q in (0.05, 0.10, 0.25, 0.50)},
                "z_quantiles": {q: round(float(np.quantile(z, q)), 3) for q in (0.01, 0.05, 0.10, 0.25, 0.50)},
                "median_rv60": round(float(np.median(np.concatenate([r[side][1] for r in pr]))), 3),
                "moneyness": {},
            }
        for m in MONEYNESS:
            res = {}
            for side in ("listed", "pool"):
                pay_w = np.array([np.maximum(m - (1 + r[side][0]), 0).mean() for r in pr])
                hit_w = np.array([(1 + r[side][0] < m).mean() for r in pr])
                cost_w = np.array([bs_put(m, T, X_GRID[:, None] * r[side][1][None, :]).mean(axis=1) for r in pr])
                xs = breakeven(pay_w, cost_w)
                bx = np.array([breakeven(pay_w[b], cost_w[b]) for b in boots])
                gi = {g: int(np.argmin(np.abs(X_GRID - g))) for g in (1.0, 1.25, 1.5)}
                res[side] = {
                    "breakeven_x": round(xs, 2),
                    "breakeven_x_ci95": [round(float(np.quantile(bx, 0.025)), 2), round(float(np.quantile(bx, 0.975)), 2)],
                    "hit_rate": round(float(hit_w.mean()), 3),
                    "mean_payoff": round(float(pay_w.mean()), 4),
                    "payoff_over_cost": {str(g): round(float(pay_w.mean() / cost_w[:, j].mean()), 2) for g, j in gi.items()},
                    "breakeven_x_by_year": {str(y): round(breakeven(pay_w[years == y], cost_w[years == y]), 2)
                                            for y in sorted(set(years))},
                    "_boot": bx,
                }
            diff = res["listed"].pop("_boot") - res["pool"].pop("_boot")
            res["listed_minus_pool_ci95"] = [round(float(np.quantile(diff, 0.025)), 2), round(float(np.quantile(diff, 0.975)), 2)]
            for side in ("listed", "pool"):
                out_h[side]["moneyness"][str(m)] = res[side]
            out_h.setdefault("listed_minus_pool_ci95", {})[str(m)] = res["listed_minus_pool_ci95"]
        puts[f"H{h}"] = out_h
        logger.info("puts H=%d done", h)
    report["B_puts"] = puts

    OUT.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("wrote %s", OUT)
    for h in horizons:
        t = tests[h]
        logger.info("H=%-2d pct %+.4f  NW t %+.2f  neg %.0f%%  halves %s  %s", h, t["percentile_excess"], t["nw_t"],
                    100 * t["weeks_negative"], t["halves"], "PASS" if t.get("pass") else ("control" if h == CONTROL else "fail"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--fetch-splits", action="store_true")
    args = ap.parse_args()
    if args.train:
        import qlib
        from qlib.constant import REG_US
        qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
        train()
        return 0
    if args.fetch_splits:
        syms = sorted({l.split("\t")[0] for l in (QLIB_DIR / "instruments" / f"{MARKET}.txt")
                       .read_text(encoding="utf-8").splitlines() if l})
        fetch_splits(syms)
        return 0
    return analyse()


if __name__ == "__main__":
    raise SystemExit(main())
