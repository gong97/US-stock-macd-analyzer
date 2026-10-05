r"""Replicating the A-share dividend-spread timing test on US utilities.

Why test this
-------------
Second replication batch, fourth item. In the A-share repo (Macd-Qlib-Analyzer), dividend_spread_timing.py
(2013-01 ~ 2026-03, nine high-dividend utilities around China Yangtze Power): the spread "trailing dividend
yield - 10-year government yield", as a percentile of each stock's own last 750 sessions, against the group's
next 120-session return. Slope +0.073, NW t +1.10 against a permutation threshold of +2.01; both halves
positive; top third of months +6.53% vs bottom third +4.18% -- not passed. The group's simple rule (hold when
the percentile >= 0.2, else cash) cut drawdown, but the predictive test failed.

US utilities are the classic "bond proxies": the same spread is the usual valuation anchor.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share results above and the A-share script's design.
- Common knowledge: the US 10-year yield fell from about 6.5% (2000) to 0.5% (2020) and rose to about 5%
  (2023); utilities did well while rates fell -- the same confounder the A-share test admitted.
- This repo's replications so far (cache/sectors.json lists 31 S&P 500 utilities today).
- No dividend yield, spread or return of these stocks computed before this was committed (the --smoke run
  prints data coverage only: 31 utilities, 27 priced from 2000, one each from 2003, 2008, 2016 (VST) and 2022
  (CEG); DGS10 2000-01-03 ~ 2026-10-02).

Definitions (differences from the A-share script are marked *)
--------------------------------------------------------------
    Group     * today's 31 S&P 500 utilities (cache/sectors.json, GICS sector), all included -- no hand-picked
                "same style" list. A-shares: nine names the user confirmed.
    Data      * Yahoo daily prices and dividends from 2000-01-01 (auto_adjust off): split-adjusted close for the
                yield, total-return (adjusted) open / close for returns; FRED DGS10 for the 10-year yield.
                qlib's US data starts in 2015, too short for a 750-session look-back plus enough rate cycles.
    Yield     * trailing yield = the last four dividends (all ex-dates within 400 days) / split-adjusted close;
                fewer than four in 400 days -> missing (suspended payers drop out). A-shares: per report type,
                ex-dates within 400 days (annual / semi-annual payers).
    Spread      yield (%) - that day's 10-year yield (%), the yield carried forward over missing days.
    Signal      S = percentile of the spread within the stock's own previous 750 sessions (today excluded, at
                least 500); 0 = dearest, 1 = cheapest.
    Return      month-end t signal, buy at the next open, hold 120 sessions: close[t+120] / open[t+1] - 1.
    Series      x_t = mean S over the group's stocks with a signal; y_t = mean return of the same stocks.
                Signal months 2003-01 ~ 2026-03 (the last with a complete 120-session return).
    Statistic   slope of y on x, Newey-West t with lag 12.
    Threshold * x shifted circularly by k months, k from +/-[42, 150], 200 draws, 97.5th percentile of t.
                A-shares used +/-[24, 120]; 42 = 36 months of look-back + 6 of holding, the workflow rule found
                2026-10-04 (a shorter backward shift puts the spread's own price move inside the window).
    Halves    * 2003-01 ~ 2014-07 / 2014-08 ~ 2026-03 (the middle of this longer sample).

Pre-registered criteria (written 2026-10-05, before any yield, spread or return was computed)
------------------------------------------------------------------------------------------
Single hypothesis "a high spread percentile (cheap against bonds) is followed by a higher 6-month return for
this group". All must hold, as in A-shares:
    1. slope > 0 and NW t >= the permutation threshold
    2. both halves' slopes > 0
    3. the months in the top third of x have a higher mean y than the bottom third

Reported, not used to decide
----------------------------
- the practical rule (hold names with S >= 0.2, others in cash at the 10-year yield) against holding all:
  annual return, volatility, Sharpe over the 10-year yield, maximum drawdown
- NextEra (NEE, the largest US utility) alone, as A-shares reported China Yangtze Power alone
- 60- and 250-session holding; the raw spread instead of its own percentile
- the A-share window only (signal months 2013-01 ~ 2026-03)

Admitted limits
---------------
- Few independent periods: 23 years of half-year holdings, about 46 non-overlapping observations, and two
  big rate cycles.
- Rate trend confounding: falling rates raise the spread and lift utilities together; the own-history
  percentile only partly removes it. The 31 names move together: the group is close to one series.
- Survivors and today's index members; independent power producers (AES, NRG, VST, CEG) are less bond-like.

Decided in advance
------------------
- Recorded with the A-share comparison. No change to this repo's report without the user.
- Changing the window, the holding period or the group after the results is a new hypothesis.

Results (2026-10-05; 279 signal months, 26.8 stocks a month; 200 draws)
-----------------------------------------------------------------------
**Not passed, as in A-shares** -- and the sign is wrong: slope -0.0253, NW t -0.62 (threshold +1.71, null
median +0.30); halves -0.0541 (t -0.98) / +0.0013 (t +0.03); top third of months +4.57% over the next 120
sessions, bottom third +5.84%. A-share: slope +0.073, t +1.10.
Listed only:
    rule (cash below 0.2)  +9.48% a year, vol 11.3%, Sharpe +0.59, max drawdown -33.4%
    holding all            +11.52% a year, vol 14.2%, Sharpe +0.62, max drawdown -33.4%
    (A-share: the rule cut the group's drawdown from -44.6% to -32.1%; here it cuts nothing and costs 2
    points a year)
    NEE alone: slope +0.0254 (t +0.62); rule +12.81% vs holding +13.82%, drawdown -33.3% vs -37.5%
    60 / 250 sessions: slopes -0.0097 (t -0.41) / -0.0395 (t -0.58); raw spread +0.0073 (t +0.93);
    the A-share window (2013-01 on) -0.0069 (t -0.15)

Usage
-----
    .\.venv\Scripts\python.exe scripts\replicate_dividend_timing.py --fetch   # Yahoo + FRED into cache/
    .\.venv\Scripts\python.exe scripts\replicate_dividend_timing.py --smoke   # coverage only
    .\.venv\Scripts\python.exe scripts\replicate_dividend_timing.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "cache" / "div_timing"
OUTPUT = REPO / "docs" / "replicate_dividend_timing.json"
SECTORS = REPO / "cache" / "sectors.json"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
DATA_START = "2000-01-01"
TRAIL, TRAIL_MIN = 750, 500
HOLD = 120
LAG = 12
SIGNAL_FROM, SIGNAL_TO = pd.Timestamp("2003-01-01"), pd.Timestamp("2026-03-31")
ASHARE_FROM = pd.Timestamp("2013-01-01")
SPLIT = pd.Timestamp("2014-08-01")
DRAWS, MIN_K, MAX_K, SIG = 200, 42, 150, 0.025
RULE_CUT = 0.2
DIV_DAYS = 400
FOCUS = "NEE"
SEED = 20261005


def group() -> list[str]:
    sectors = json.loads(SECTORS.read_text(encoding="utf-8"))
    return sorted(s for s, v in sectors.items() if v == "Utilities")


def fetch() -> None:
    import requests
    import yfinance as yf

    CACHE.mkdir(parents=True, exist_ok=True)
    syms = group()
    raw = yf.download(syms, start=DATA_START, auto_adjust=False, actions=True, progress=False, threads=True,
                      group_by="ticker")
    rows = []
    for s in syms:
        fr = raw[s].dropna(how="all")
        fr = fr.assign(symbol=s)
        rows.append(fr.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out.columns = [str(c).lower().replace(" ", "_") for c in out.columns]
    out.to_parquet(CACHE / "prices.parquet")
    r = requests.get(FRED_URL, timeout=60)
    r.raise_for_status()
    (CACHE / "dgs10.csv").write_text(r.text, encoding="utf-8")
    print(f"{out['symbol'].nunique()} symbols, {len(out)} rows; DGS10 {len(r.text.splitlines())} lines")


def load():
    p = pd.read_parquet(CACHE / "prices.parquet")
    p["date"] = pd.to_datetime(p["date"]).dt.tz_localize(None).dt.normalize()
    wide = lambda c: p.pivot(index="date", columns="symbol", values=c).sort_index()  # noqa: E731
    close, adj, opn, div = wide("close"), wide("adj_close"), wide("open"), wide("dividends")
    adj_open = opn * adj / close
    y = pd.read_csv(CACHE / "dgs10.csv")
    y.columns = ["date", "y10"]
    y["date"] = pd.to_datetime(y["date"])
    y10 = pd.to_numeric(y.set_index("date")["y10"], errors="coerce")
    y10 = y10.reindex(close.index.union(y10.index)).ffill().reindex(close.index)
    return close, adj, adj_open, div, y10


def dividend_yield(close: pd.DataFrame, div: pd.DataFrame) -> pd.DataFrame:
    """Last four dividends (ex-dates within DIV_DAYS) / split-adjusted close, in percent."""
    out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    idx = close.index.to_numpy()
    for s in close.columns:
        d = div[s]
        d = d[d > 0]
        dates, amts = d.index.to_numpy(), d.to_numpy()
        vals = np.full(len(idx), np.nan)
        for i, t in enumerate(idx):
            k = np.searchsorted(dates, t, side="right")
            if k >= 4 and (t - dates[k - 4]).astype("timedelta64[D]").astype(int) <= DIV_DAYS:
                vals[i] = amts[k - 4:k].sum()
        out[s] = vals / close[s].to_numpy() * 100
    return out


def trailing_pct(s: pd.Series) -> pd.Series:
    v = s.to_numpy(float)
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        past = v[max(0, t - TRAIL):t]
        past = past[np.isfinite(past)]
        if len(past) >= TRAIL_MIN and np.isfinite(v[t]):
            out[t] = (past < v[t]).mean()
    return pd.Series(out, index=s.index)


def monthly(adj_open, adj, sig, codes, hold, start=SIGNAL_FROM):
    cal = adj.index
    ends = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()
    rows = []
    for t in ends:
        if not (start <= t <= SIGNAL_TO):
            continue
        i = cal.get_loc(t)
        if i + hold >= len(cal):
            continue
        s = sig.loc[t, codes]
        r = adj.iloc[i + hold][codes] / adj_open.iloc[i + 1][codes] - 1
        ok = s.notna() & r.notna()
        if ok.sum() == 0:
            continue
        rows.append({"date": t, "x": float(s[ok].mean()), "y": float(r[ok].mean()), "n": int(ok.sum())})
    return pd.DataFrame(rows).set_index("date")


def nw_ols(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[float, float]:
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    n = len(y)
    S = (X * u[:, None]).T @ (X * u[:, None]) / n
    for k in range(1, lag + 1):
        g = (X[k:] * u[k:, None]).T @ (X[:-k] * u[:-k, None]) / n
        S += (1 - k / (lag + 1)) * (g + g.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    return float(beta[1]), float(beta[1] / np.sqrt(V[1, 1]))


def slope_stats(m: pd.DataFrame) -> dict:
    b, t = nw_ols(m["y"].to_numpy(), m["x"].to_numpy(), LAG)
    hi, lo = m["x"].quantile(2 / 3), m["x"].quantile(1 / 3)
    return {"slope": b, "t": t, "months": int(len(m)),
            "top_third_y": float(m.loc[m["x"] >= hi, "y"].mean()),
            "bottom_third_y": float(m.loc[m["x"] <= lo, "y"].mean())}


def rule_backtest(adj_open, adj, sig, y10, codes) -> dict:
    cal = adj.index
    ends = [d for d in pd.Series(cal, index=cal).groupby(cal.to_period("M")).max() if SIGNAL_FROM <= d]
    rule, hold, cash = [], [], []
    for k in range(len(ends) - 1):
        t, nxt = ends[k], ends[k + 1]
        i, j = cal.get_loc(t), cal.get_loc(nxt)
        if j + 1 >= len(cal):
            break
        r = adj_open.iloc[j + 1][codes] / adj_open.iloc[i + 1][codes] - 1
        s = sig.loc[t, codes]
        avail = r.notna() & s.notna()
        if avail.sum() == 0:
            continue
        c = float(y10.loc[t]) / 100 / 12
        w_in = s[avail] >= RULE_CUT
        rule.append(float((r[avail][w_in].sum() + c * (~w_in).sum()) / avail.sum()))
        hold.append(float(r[avail].mean()))
        cash.append(c)
    out = {}
    for name, series in (("rule", rule), ("buy_hold", hold)):
        x, c = np.array(series), np.array(cash)
        nav = np.cumprod(1 + x)
        out[name] = {"ann_return": float(nav[-1] ** (12 / len(x)) - 1), "ann_vol": float(x.std() * np.sqrt(12)),
                     "sharpe": float((x - c).mean() / (x - c).std() * np.sqrt(12)),
                     "max_dd": float((nav / np.maximum.accumulate(nav) - 1).min())}
    out["months"] = len(rule)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch()
        return 0
    close, adj, adj_open, div, y10 = load()
    codes = [s for s in group() if s in close.columns]
    first = close.apply(lambda s: s.first_valid_index())
    print(f"{len(codes)} utilities; first price dates: {first.dt.year.value_counts().sort_index().to_dict()}; "
          f"10-year yield {y10.first_valid_index().date()} ~ {y10.last_valid_index().date()}")
    if args.smoke:
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    dy = dividend_yield(close, div)
    spread = dy.sub(y10, axis=0)
    sig = spread.apply(trailing_pct)
    m = monthly(adj_open, adj, sig, codes, HOLD)
    main_s = slope_stats(m)
    halves = {"first": slope_stats(m[m.index < SPLIT]), "second": slope_stats(m[m.index >= SPLIT])}
    rng = np.random.default_rng(SEED)
    ks = rng.integers(MIN_K, MAX_K + 1, size=DRAWS) * rng.choice([-1, 1], size=DRAWS)
    null = [nw_ols(m["y"].to_numpy(), np.roll(m["x"].to_numpy(), int(k)), LAG)[1] for k in ks]
    thr = float(np.quantile(null, 1 - SIG))
    ok = bool(main_s["slope"] > 0 and main_s["t"] >= thr and halves["first"]["slope"] > 0
              and halves["second"]["slope"] > 0 and main_s["top_third_y"] > main_s["bottom_third_y"])
    extra = {
        "rule": rule_backtest(adj_open, adj, sig, y10, codes),
        "focus": {"slope": slope_stats(monthly(adj_open, adj, sig, [FOCUS], HOLD)),
                  "rule": rule_backtest(adj_open, adj, sig, y10, [FOCUS])},
        "other_hold": {h: slope_stats(monthly(adj_open, adj, sig, codes, h)) for h in (60, 250)},
        "raw_spread": slope_stats(monthly(adj_open, adj, spread, codes, HOLD)),
        "ashare_window": slope_stats(monthly(adj_open, adj, sig, codes, HOLD, start=ASHARE_FROM)),
        "latest": {s: {"yield": float(dy[s].dropna().iloc[-1]), "spread": float(spread[s].dropna().iloc[-1]),
                       "pct": float(sig[s].dropna().iloc[-1])} for s in codes if sig[s].notna().any()},
    }
    out = {"verdict": "passed" if ok else "not passed", "threshold": thr, "null_median": float(np.median(null)),
           "main": main_s, "halves": halves, "mean_n": float(m["n"].mean()), **extra}
    OUTPUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    print(f"\n{out['verdict'].upper()}: slope {main_s['slope']:+.4f}, NW t {main_s['t']:+.2f} (threshold {thr:+.2f}, "
          f"null median {np.median(null):+.2f}); {main_s['months']} months, {m['n'].mean():.1f} stocks a month")
    print(f"  halves {halves['first']['slope']:+.4f} (t {halves['first']['t']:+.2f}) / {halves['second']['slope']:+.4f} "
          f"(t {halves['second']['t']:+.2f}); top third {main_s['top_third_y']:+.2%}, bottom third {main_s['bottom_third_y']:+.2%}")
    for name in ("rule", "buy_hold"):
        r = extra["rule"][name]
        print(f"  group {name:9s} {r['ann_return']:+.2%} a year, vol {r['ann_vol']:.1%}, Sharpe {r['sharpe']:+.2f}, "
              f"max drawdown {r['max_dd']:+.1%}")
    fs = extra["focus"]
    print(f"  {FOCUS} slope {fs['slope']['slope']:+.4f} (t {fs['slope']['t']:+.2f}); rule {fs['rule']['rule']['ann_return']:+.2%} "
          f"vs hold {fs['rule']['buy_hold']['ann_return']:+.2%}, drawdown {fs['rule']['rule']['max_dd']:+.1%} vs "
          f"{fs['rule']['buy_hold']['max_dd']:+.1%}")
    for h, s in extra["other_hold"].items():
        print(f"  {h}-session slope {s['slope']:+.4f} (t {s['t']:+.2f})")
    print(f"  raw spread slope {extra['raw_spread']['slope']:+.4f} (t {extra['raw_spread']['t']:+.2f}); "
          f"A-share window slope {extra['ashare_window']['slope']:+.4f} (t {extra['ashare_window']['t']:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
