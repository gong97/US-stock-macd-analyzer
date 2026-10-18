r"""Does the ML score rank better among high-volatility, liquid stocks? (A-share replication)

Why test this / what came before
--------------------------------
Macd-Qlib-Analyzer scripts/ml_vol_liquidity_subset.py (2026-10-11, ledger ml-vol-liq-better / ml-vol-liq-rank):
on 2023-2024 out-of-sample predictions the A-share model's daily Rank IC was 0.130 inside S = (predicted
volatility in the day's top third AND 20-day turnover above the day's median) against 0.055 elsewhere
(difference NW t 4.05, 7/8 windows); S alone t 9.03, 8/8. The A-share report now tags those names "ML more
reliable". 2026-10-18 the user asked whether the same holds in the US.

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- The A-share numbers above.
- US: the model ranks broad_pit (Rank IC +0.0589, t 5.80, 9/9) and not the S&P 500 (+0.0005): large, liquid,
  low-volatility names are where it fails (docs/walkforward_pit_broad_vs_sp500.json).
- US ML bottom-10 lists are very volatile names: median RV60 116% vs the pool's 36% (docs/ml_put_horizon.json).
- The predictions used here (~/.qlib/research/ml_put_horizon_preds.parquet, the registered broad_pit walk-forward,
  9 windows, test 2022-01-30 ~ 2026-06-30) have been used for the bottom-10 put test; no Rank IC by volatility,
  liquidity or any subset has been computed on them.

Definitions (as the A-share script, US data)
--------------------------------------------
Pool          each test day: names with a prediction (broad_pit point-in-time) and a valid return and features.
Predicted vol mean of the annualised std of daily returns over the last 5 / 20 / 60 sessions (the A-share
              report's definition); "high" = the day's top third of the pool.
Liquidity     20-session mean of close x volume (adjusted data; a ranking within the day, so the dividend
              adjustment barely matters); "liquid" = at or above the day's pool median.
S / R         S = high vol AND liquid; R = the rest of the pool.
Return        r10 = close[T+10] / open[T+1] - 1, |r10| > 200% masked (the model's label).
Statistic     daily Spearman(score, r10) inside S and inside R (days with >= 30 names in each); t = Newey-West,
              lag 9, on the daily series. Windows = the 9 walk-forward test segments. Halves = test days before /
              from the median test date.

Pre-registered criteria (written 2026-10-18, before any subset IC on these predictions)
----------------------------------------------------------------------------------------
Family of 2, Holm (one-sided, larger t first: 2.24 / 1.96, stop at the first failure):
    V1  S ranks better than R: mean of IC(S) - IC(R) > 0, NW t over its threshold.
    V2  S ranks at all: mean IC(S) > 0, NW t over its threshold.
An item passes only if also: >= 6/9 windows positive, and both halves positive.

Reported but not used to decide
-------------------------------
IC(R); volatility terciles alone; liquidity halves alone; mean size of S; inside S, the 10-day within-day
percentile of the lowest and highest score quintiles; the same on the S&P 500 subset; the same with the pool
cut to adjusted close >= $5 (the point-in-time universe admits reverse-split penny names through adjusted
prices, see pit-universe-retest).

Decided in advance
------------------
- V1 and V2 pass -> propose to the user a US tag like the A-share one, on the report's ML bottom-10 section
  (the only place the US report shows ML), plus a forward review; nothing changes without the user.
- only V2 passes -> the model ranks inside S but no better than elsewhere: a sentence in docs/ml-findings.md.
- V2 fails -> the A-share pattern does not carry over; nothing changes.

Usage
-----
    .venv\Scripts\python scripts\ml_vol_liquidity_us.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "us_data_pit"
PREDS = Path.home() / ".qlib" / "research" / "ml_put_horizon_preds.parquet"
OUT = REPO / "docs" / "ml_vol_liquidity_us.json"
HOLM = (2.24, 1.96)
NW_LAG = 9
MIN_NAMES = 30
MIN_WINDOWS = 6
MAX_ABS_RETURN = 2.0


def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    var = u @ u / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else float("nan")


def load_panel(instruments: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
    f = D.features(instruments, ["$open", "$close", "$volume"], start_time=start, end_time=end)
    f.columns = ["open", "close", "volume"]
    return {c: f[c].unstack(level="instrument").sort_index() for c in f.columns}


def daily_ic(frame: pd.DataFrame) -> float:
    if len(frame) < MIN_NAMES:
        return float("nan")
    return float(frame["score"].rank().corr(frame["r10"].rank()))


def summarize(series: pd.Series, windows: pd.Series, halves_cut: pd.Timestamp) -> dict:
    s = series.dropna()
    per_window = s.groupby(windows.reindex(s.index)).mean()
    return {
        "mean": float(s.mean()), "nw_t": nw_t(s.to_numpy()), "days": int(len(s)),
        "windows_positive": int((per_window > 0).sum()), "windows": int(len(per_window)),
        "per_window": [round(float(v), 4) for v in per_window],
        "halves": [float(s[s.index < halves_cut].mean()), float(s[s.index >= halves_cut].mean())],
    }


def main() -> int:
    preds = pd.read_parquet(PREDS)
    dates = preds.index.get_level_values("datetime")
    instruments = sorted(preds.index.get_level_values("instrument").unique())
    start = (dates.min() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end = (dates.max() + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    px = load_panel(instruments, start, end)
    close, opn, vol = px["close"], px["open"], px["volume"]

    ret = close / close.shift(1) - 1
    pred_vol = sum(ret.rolling(w, min_periods=max(3, int(w * 0.8))).std() for w in (5, 20, 60)) / 3 * math.sqrt(252)
    liq = (close * vol).rolling(20, min_periods=15).mean()
    r10 = close.shift(-10) / opn.shift(-1) - 1
    r10 = r10.where(r10.abs() <= MAX_ABS_RETURN)

    df = preds.copy()
    for name, wide in (("pred_vol", pred_vol), ("liq", liq), ("r10", r10), ("close", close)):
        df[name] = wide.stack().reindex(df.index)
    df = df.dropna(subset=["score", "pred_vol", "liq", "r10"])
    day = df.groupby(level="datetime")
    df["vol_rank"] = day["pred_vol"].rank(pct=True)
    df["liq_rank"] = day["liq"].rank(pct=True)
    df["in_s"] = (df["vol_rank"] > 2 / 3) & (df["liq_rank"] >= 0.5)

    windows = df["window"].groupby(level="datetime").first()
    test_days = windows.index
    halves_cut = test_days[len(test_days) // 2]

    def ic_by(mask_fn, frame=df) -> pd.Series:
        return frame.groupby(level="datetime").apply(lambda g: daily_ic(g[mask_fn(g)]))

    ic_s = ic_by(lambda g: g["in_s"])
    ic_r = ic_by(lambda g: ~g["in_s"])
    v1 = summarize(ic_s - ic_r, windows, halves_cut)
    v2 = summarize(ic_s, windows, halves_cut)

    items = {"V1": v1, "V2": v2}
    order = sorted(items, key=lambda k: items[k]["nw_t"], reverse=True)
    stop = False
    for i, key in enumerate(order):
        it = items[key]
        ok = (not stop and it["mean"] > 0 and it["nw_t"] >= HOLM[i]
              and it["windows_positive"] >= MIN_WINDOWS and all(h > 0 for h in it["halves"]))
        it.update(threshold=HOLM[i], verdict="pass" if ok else "fail")
        stop = stop or not ok

    reported: dict = {"IC(R)": summarize(ic_r, windows, halves_cut),
                      "IC(all)": summarize(ic_by(lambda g: g["score"] == g["score"]), windows, halves_cut),
                      "mean size of S per day": float(df.groupby(level="datetime")["in_s"].sum().mean()),
                      "pool per day": float(df.groupby(level="datetime").size().mean())}
    for lo, hi, label in ((0, 1 / 3, "vol low third"), (1 / 3, 2 / 3, "vol middle third"), (2 / 3, 1.01, "vol top third")):
        reported[label] = summarize(ic_by(lambda g, lo=lo, hi=hi: (g["vol_rank"] > lo) & (g["vol_rank"] <= hi)),
                                    windows, halves_cut)["mean"]
    reported["liquid half"] = summarize(ic_by(lambda g: g["liq_rank"] >= 0.5), windows, halves_cut)["mean"]
    reported["illiquid half"] = summarize(ic_by(lambda g: g["liq_rank"] < 0.5), windows, halves_cut)["mean"]

    # inside S: 10-day within-day percentile (among the pool) of the lowest / highest score quintile
    df["r_pct"] = df.groupby(level="datetime")["r10"].rank(pct=True) - 0.5
    s_only = df[df["in_s"]].copy()
    s_only["q"] = s_only.groupby(level="datetime")["score"].rank(pct=True)
    for label, mask in (("S lowest quintile", s_only["q"] <= 0.2), ("S highest quintile", s_only["q"] > 0.8)):
        daily = s_only[mask].groupby(level="datetime")["r_pct"].mean()
        reported[f"{label} 10-day percentile"] = {"mean": float(daily.mean()), "nw_t": nw_t(daily.to_numpy())}

    sp500 = {l.split("\t")[0].strip() for l in (QLIB_DIR / "instruments" / "sp500.txt").read_text().splitlines() if l.strip()}
    in_sp = df.index.get_level_values("instrument").isin(sp500)
    sp = df[in_sp]
    reported["S&P 500: IC(S)"] = summarize(ic_by(lambda g: g["in_s"], sp), windows, halves_cut)["mean"]
    reported["S&P 500: IC(R)"] = summarize(ic_by(lambda g: ~g["in_s"], sp), windows, halves_cut)["mean"]
    five = df[df["close"] >= 5]
    reported["adjusted close >= $5: V1 mean / t"] = (lambda s: [float(s.mean()), nw_t(s.dropna().to_numpy())])(
        ic_by(lambda g: g["in_s"], five) - ic_by(lambda g: ~g["in_s"], five))

    payload = {"items": items, "reported": reported, "halves_cut": str(halves_cut.date()),
               "test_days": int(len(test_days))}
    OUT.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    print(json.dumps(payload, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
