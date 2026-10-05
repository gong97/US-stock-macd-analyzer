r"""Replicating the A-share valuation-portfolio test on US stocks: buy the cheapest third every month.

Why test this
-------------
Second replication batch (SEC data), third item. In the A-share repo (Macd-Qlib-Analyzer),
value_portfolio_backtest.py (2018-01 ~ 2026-09, CSI 300 + CSI 500 historical members, about 771 stocks a
month): after excluding "high-level overheating", buy the cheapest third by a composite of EP / BP / SP,
equal weight, rebalance monthly, against the pool's equal weight. Result: +0.13% a month, NW t +0.53, 53% of
months positive, halves -0.09% / +0.31% -- not passed (the factor's Rank IC +0.038 survived, but a portfolio
earned about 1% a year, drowned by +/-10~20% yearly value/growth swings).

US literature: the value premium was weak to negative through 2010 ~ 2020 (growth dominance), with a partial
rebound in 2021 ~ 2022.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share results above, the A-share script's design and the US literature's direction.
- This repo's replications so far, including insider (buys effective) and post-earnings drift (beat drift
  likely real, registered verdict not effective).
- Data shape only, no valuation and no return computed (2026-10-05, scripts/sec_data.py output): XBRL for
  broad companies -- NetIncomeLoss 2,587, StockholdersEquity 2,559 (USD; a few in CAD / JPY), shares
  outstanding on the cover page (dei) 2,550, weighted-average basic shares 2,553; revenue tags vary
  (RevenueFromContractWithCustomerExcludingAssessedTax 1,770, Revenues 1,729, SalesRevenueNet 813, ...).
  11.1% of quarterly net-income values are first filed more than 120 days after the period end.
- The --smoke run (coverage only): 128 rebalances, pool 800 every month; stocks with a market cap 1,645
  (2016-01) ~ 2,476 (2026-08), valued on two of three ratios median 1,955.
- A pipeline spot check at 2023-12-29 (no returns): AAPL / MSFT market cap $2,958B / $2,736B, TTM net income
  $97.0B / $77.1B, equity $62.1B / $220.7B, revenue $383.3B / $218.3B -- matching the filings; JPM came out
  6% low, which exposed that the qlib prices are dividend-adjusted with factor 1.0 (JPM 2023-09-29: $135.76
  against $145.02 traded), hence the market-cap definition below. XOM's ticker maps to a new 2026 holding
  company CIK, so its earlier filings are missing; 368 broad symbols are foreign filers (20-F / 40-F) without
  10-Q / 10-K data and drop out by construction.
- After switching to Yahoo split-adjusted closes (2,978 symbols, 830 splits), the same spot check: 2023-12-29
  AAPL $2,994B, MSFT $2,795B, JPM $492B, NVDA $1,223B (10:1 split after), GOOGL $1,752B, AMZN $1,570B;
  2021-12-31 NVDA $735B, GOOGL $1,926B (20:1 after), TSLA $1,061B (3:1 after) -- matching the market.
  Smoke rerun: market caps median 2,181 stocks, valued median 1,958, pool 800 every month.

Definitions (differences from the A-share script are marked *)
--------------------------------------------------------------
    Pool      * each rebalance day, the 800 largest stocks by market cap among broad (one ticker per SEC CIK,
                survivors only) with a valuation and an open at the entry day -- the counterpart of CSI 300 +
                CSI 500 (about 800 large and mid caps). A-shares: historical index members.
    Timing      decide after the close of the last session of each month r (2016-01 ~ 2026-08), buy at the
                next open e, hold to the next e's open. Adjusted prices (dividends included).
    Market cap* shares x split factor x split-adjusted close at r, i.e. the share count carried to r through
                any later splits (shares as of their filing date d; split factor = product of split ratios after
                d; prices and splits from Yahoo with auto_adjust off). Shares = the latest cover-page count
                (dei) filed by r, else the latest weighted-average basic count, else the balance-sheet count;
                at most 200 days old. The qlib prices cannot be used: they are dividend-adjusted with factor 1,
                which would understate early market caps of high-yield stocks and make them look cheap.
    Valuation   EP = trailing-4-quarter net income / market cap (losses kept, negative); BP = latest
                stockholders' equity / market cap (<= 0 missing); SP = trailing-4-quarter revenue / market cap
                (<= 0 missing). *Point in time by XBRL filing date (A-shares: Eastmoney daily PE/PB/PS). TTM
                needs four quarters ending within 300 days of each other, the latest within 200 days of r;
                equity within 200 days; USD only. Each ratio ranked within the pool, at least two of three,
                averaged; high = cheap.
    Exclusion   "high-level overheating" (rule A or B, the A-share definitions as in
                replicate_cross_section.py) on r or any of the 10 sessions before.
    Portfolio   P = after the exclusion, the cheapest third by the composite, equal weight.
    Benchmark   B = the whole pool, equal weight, no exclusion.
    Cost      * one-sided turnover x 0.10% (A-shares 0.30%, which includes stamp duty).
    Halves    * 2016-01 ~ 2021-06 / 2021-07 ~ 2026-09 (this repo's split; A-shares 2018~2021 / 2022~2026).

Pre-registered criteria (written 2026-10-05, before any valuation or portfolio return was computed)
-------------------------------------------------------------------------------------------------
Single hypothesis "this process beats the pool's equal weight". All must hold (as in A-shares):
    1. monthly excess (P - B, before cost) mean > 0, Newey-West t >= 1.96 (lag 3)
    2. >= 55% of months positive
    3. both halves' mean excess > 0
    4. annualised excess after cost > 0

Reported, not used to decide
----------------------------
- yearly excess, maximum drawdown of cumulative excess, turnover, annualised before / after cost
- variants: no exclusion; drop the dearest 40% and hold the rest; cheapest fifth
- the composite's monthly Rank IC within the pool
- today's S&P 500 members inside the pool only (selected by later success: flattering, read with care)

Admitted limits
---------------
- Survivors only, so the pool lacks firms that later failed; cheap firms fail more often, which flatters P.
- No sector neutrality: the cheap third leans to financials, energy and utilities.
- XBRL filing dates can lag the earnings release by weeks: valuations update later than the market's.
- Companies re-registered under a new CIK (e.g. ExxonMobil Holdings, 2026) lose their earlier filings.
- A split between a cover-page date and its filing date would mis-scale that month's market cap (rare).

Decided in advance
------------------
- Recorded with the A-share comparison. No change to this repo's report without the user.

Results (2026-10-05; 128 months, pool 800, about 61 names excluded for overheating a month)
-----------------------------------------------------------------------------------------
**Not passed, as in A-shares** -- and weaker: the composite has no ranking power in the US at all.
                      monthly excess  NW t   positive  halves           annual gross / net  | A-share
    P (the test)          +0.00%      +0.03    47%     -0.18% / +0.20%   -0.14% / -0.33%    | +0.13%, t +0.53
Listed only: absolute annual P +12.62% / pool +13.13%; turnover 16% a month; excess maximum drawdown -23.5%;
Rank IC within the pool +0.0046 (48% of months positive; A-share +0.0378). Yearly excess 2016 +7.6%, 2017
-3.7%, 2018 -4.4%, 2019 -5.6%, 2020 -8.9%, 2021 +11.6%, 2022 +10.3%, 2023 -5.1%, 2024 -3.0%, 2025 +2.1%:
the value/growth swing, nothing in between. Variants: no exclusion +0.03% (t +0.21), cheapest fifth +0.04%
(+0.20), drop the dearest 40% -0.03% (-0.28), today's S&P 500 members -0.06% (-0.41).

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\replicate_value.py --fetch-raw   # Yahoo split-adjusted closes + splits
    .\.venv\Scripts\python.exe scripts\replicate_value.py --smoke   # pool sizes and coverage only, no returns
    .\.venv\Scripts\python.exe scripts\replicate_value.py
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

from replicate_cross_section import DIST_MA20, HEAT_MULT, HEAT_PCT, HEAT_WINDOW, ZONE_RATIO, ZONE_WINDOW  # noqa: E402
from replicate_insider import one_ticker_per_cik  # noqa: E402
from replicate_pead import quarterly_net_income  # noqa: E402
from sec_data import SEC_DIR  # noqa: E402
from skill_eval import HALF_SPLIT, QLIB_DATA_DIR  # noqa: E402

OUTPUT = REPO / "docs" / "replicate_value.json"
RAW_DIR = REPO / "cache" / "value_raw"
DATA_START = "2015-01-01"
FIRST_R, LAST_R = pd.Timestamp("2016-01-01"), pd.Timestamp("2026-08-31")
POOL_N = 800
FRESH_DAYS, TTM_SPAN = 200, 300
EXCLUDE_LOOKBACK = 10
COST = 0.0010
NW_LAG = 3
REVENUE = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
           "RevenueFromContractWithCustomerIncludingAssessedTax"]


def quarterly(concepts: list[str]) -> pd.DataFrame:
    """Single-quarter values for flow concepts, first-filed, Q4 = annual - nine months; concept priority per quarter."""
    f = pd.read_parquet(SEC_DIR / "facts.parquet")
    f = f[f["concept"].isin(concepts) & f["form"].isin(["10-Q", "10-K"]) & (f["unit"] == "USD")
          & f["start"].notna()].copy()
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c])
    f["days"] = (f["end"] - f["start"]).dt.days
    f["prio"] = f["concept"].map({c: i for i, c in enumerate(concepts)})
    f = f.sort_values("filed").drop_duplicates(["cik", "concept", "start", "end"], keep="first")
    q = f[f["days"].between(80, 100)][["cik", "prio", "end", "val", "filed"]]
    ytd9 = f[f["days"].between(260, 290)][["cik", "prio", "start", "val"]].rename(columns={"val": "v9"})
    fy = f[f["days"].between(350, 380) & (f["form"] == "10-K")][["cik", "prio", "start", "end", "val", "filed"]]
    q4 = fy.merge(ytd9, on=["cik", "prio", "start"])
    q4["val"] = q4["val"] - q4["v9"]
    out = pd.concat([q, q4[["cik", "prio", "end", "val", "filed"]]], ignore_index=True)
    out = out.sort_values(["cik", "end", "prio", "filed"]).drop_duplicates(["cik", "end"], keep="first")
    return out[["cik", "end", "val", "filed"]].reset_index(drop=True)


def instant(concepts: list[str], unit: str) -> pd.DataFrame:
    f = pd.read_parquet(SEC_DIR / "facts.parquet")
    f = f[f["concept"].isin(concepts) & (f["unit"] == unit)].copy()
    f["prio"] = f["concept"].map({c: i for i, c in enumerate(concepts)})
    for c in ("end", "filed"):
        f[c] = pd.to_datetime(f[c])
    return f[["cik", "prio", "end", "val", "filed"]]


def asof_ttm(q: pd.DataFrame, r: pd.Timestamp) -> pd.Series:
    """Per CIK: sum of the latest four quarters filed by r (span <= TTM_SPAN days, latest within FRESH_DAYS)."""
    k = q[q["filed"] <= r].sort_values(["cik", "end"]).groupby("cik").tail(4)
    g = k.groupby("cik")
    ok = (g.size() == 4) & ((g["end"].max() - g["end"].min()).dt.days <= TTM_SPAN) \
        & ((r - g["end"].max()).dt.days <= FRESH_DAYS)
    return g["val"].sum()[ok]


def asof_latest(f: pd.DataFrame, r: pd.Timestamp) -> pd.DataFrame:
    """Per CIK: the highest-priority concept's latest value filed by r and at most FRESH_DAYS old."""
    k = f[(f["filed"] <= r) & ((r - f["end"]).dt.days <= FRESH_DAYS)]
    k = k.sort_values(["cik", "prio", "end", "filed"], ascending=[True, True, False, False])
    return k.groupby("cik").head(1)


def fetch_raw(symbols: list[str]) -> None:
    """Yahoo daily closes adjusted for splits only (auto_adjust off) and the split history."""
    import time

    import yfinance as yf

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    closes: dict[str, pd.Series] = {}
    splits: list[tuple[str, pd.Timestamp, float]] = []

    def batch(syms: list[str]) -> None:
        try:
            raw = yf.download(syms, start=DATA_START, interval="1d", auto_adjust=False, actions=True,
                              progress=False, threads=True, group_by="ticker")
        except Exception as exc:  # throttling is transient; the retry pass picks these up
            print(f"  batch of {len(syms)} failed: {exc}", flush=True)
            return
        if raw is None or raw.empty:
            return
        for s in syms:
            try:
                fr = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            fr = fr.dropna(how="all")
            if fr.empty or "Close" not in fr:
                continue
            closes[s] = fr["Close"]
            if "Stock Splits" in fr:
                sp = fr["Stock Splits"]
                splits.extend((s, d, float(v)) for d, v in sp[sp > 0].items())

    for i in range(0, len(symbols), 100):
        batch(symbols[i:i + 100])
        print(f"  {min(i + 100, len(symbols))}/{len(symbols)}", flush=True)
    for attempt in (1, 2):
        missing = [s for s in symbols if s not in closes]
        if not missing:
            break
        time.sleep(5 * attempt)
        for i in range(0, len(missing), 25):
            batch(missing[i:i + 25])
            time.sleep(1.0)
    pd.DataFrame(closes).sort_index().to_parquet(RAW_DIR / "close_split.parquet")
    pd.DataFrame(splits, columns=["symbol", "date", "ratio"]).to_parquet(RAW_DIR / "splits.parquet")
    missing = [s for s in symbols if s not in closes]
    print(f"split-adjusted closes for {len(closes)}/{len(symbols)} symbols, {len(splits)} splits; missing e.g. "
          f"{missing[:10]}", flush=True)


def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fetch-raw", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    raw = D.features(D.instruments("broad"), ["$open", "$close", "$volume"], start_time=DATA_START)
    raw.columns = ["open", "close", "volume"]
    wide = {c: raw[c].unstack(level=0).sort_index() for c in raw.columns}
    close, opn, volume = wide["close"], wide["open"], wide["volume"]
    prices = {s: pd.DataFrame({"close": close[s], "volume": volume[s]}).dropna() for s in close.columns}
    cik_to_sym = one_ticker_per_cik(prices)
    sym_of = pd.Series(cik_to_sym)
    if args.fetch_raw:
        fetch_raw(sorted(set(cik_to_sym.values())))
        return 0
    close_split = pd.read_parquet(RAW_DIR / "close_split.parquet")
    close_split.index = pd.to_datetime(close_split.index).tz_localize(None).normalize()
    splits = pd.read_parquet(RAW_DIR / "splits.parquet")
    splits["date"] = pd.to_datetime(splits["date"]).dt.tz_localize(None).dt.normalize()
    split_table = {s: (g["date"].to_numpy(), g["ratio"].to_numpy()) for s, g in splits.sort_values("date").groupby("symbol")}

    def split_after(symbol: str, d: pd.Timestamp) -> float:
        """Product of split ratios strictly after d (1.0 when none)."""
        if symbol not in split_table:
            return 1.0
        dates, ratios = split_table[symbol]
        return float(np.prod(ratios[dates > np.datetime64(d)]))

    # overheating flags (A-share rules A and B), then "any in the last 11 sessions"
    high_zone = close >= close.rolling(ZONE_WINDOW, min_periods=ZONE_WINDOW).max() * ZONE_RATIO
    dist = close / close.rolling(20, min_periods=20).mean() - 1
    normal = volume.shift(1).rolling(HEAT_WINDOW, min_periods=HEAT_WINDOW // 2).median()
    heat = volume / normal.where(normal > 0)
    pct = (close / close.shift(1) - 1) * 100
    hot = (high_zone & (dist > DIST_MA20)) | (high_zone & (heat > HEAT_MULT) & (pct > HEAT_PCT))
    hot_recent = hot.astype(float).rolling(EXCLUDE_LOOKBACK + 1, min_periods=1).max() > 0

    ni = quarterly_net_income()[["cik", "end", "val", "filed"]]
    rev = quarterly(REVENUE)
    eq = instant(["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "USD")
    sh_dei = instant(["EntityCommonStockSharesOutstanding"], "shares")
    sh_alt = pd.read_parquet(SEC_DIR / "facts.parquet")
    sh_alt = sh_alt[sh_alt["concept"].isin(["WeightedAverageNumberOfSharesOutstandingBasic",
                                            "CommonStockSharesOutstanding"]) & (sh_alt["unit"] == "shares")].copy()
    sh_alt["prio"] = sh_alt["concept"].map({"WeightedAverageNumberOfSharesOutstandingBasic": 1,
                                            "CommonStockSharesOutstanding": 2})
    for c in ("end", "filed"):
        sh_alt[c] = pd.to_datetime(sh_alt[c])
    shares_all = pd.concat([sh_dei, sh_alt[["cik", "prio", "end", "val", "filed"]]], ignore_index=True)

    days = close.index
    month_end = pd.Series(days, index=days).groupby(days.to_period("M")).last()
    rebal = [d for d in month_end if FIRST_R <= d <= LAST_R]
    entry = {r: days[days.get_loc(r) + 1] for r in rebal}
    sp500 = set(D.list_instruments(D.instruments("sp500"), as_list=True))

    periods, coverage = [], []
    prev_p = None
    for i, r in enumerate(rebal):
        e = entry[r]
        e_next = entry[rebal[i + 1]] if i + 1 < len(rebal) else None
        if e_next is None:  # last rebalance: hold to the open after the next month end
            nxt = month_end[month_end > r]
            if len(nxt) and days.get_loc(nxt.iloc[0]) + 1 < len(days):
                e_next = days[days.get_loc(nxt.iloc[0]) + 1]
        # shares -> market cap at r
        sh = asof_latest(shares_all, r)
        sh = sh[sh["cik"].isin(sym_of.index)]
        sym = sh["cik"].map(sym_of)
        px = close_split.loc[r] if r in close_split.index else pd.Series(dtype=float)
        mcap = {}
        for s, n, d in zip(sym, sh["val"], sh["filed"]):
            p = px.get(s)
            if p is None or not np.isfinite(p) or n <= 0:
                continue
            mcap[s] = n * split_after(s, d) * p
        mcap = pd.Series(mcap, dtype=float)
        ttm_ni = asof_ttm(ni, r).rename(index=sym_of).reindex(mcap.index)
        ttm_rev = asof_ttm(rev, r).rename(index=sym_of).reindex(mcap.index)
        e_lat = asof_latest(eq, r)
        book = pd.Series(e_lat["val"].to_numpy(), index=e_lat["cik"].map(sym_of)).dropna()
        book = book[~book.index.duplicated()].reindex(mcap.index)
        val = pd.DataFrame({"EP": ttm_ni / mcap, "BP": (book / mcap).where(book > 0),
                            "SP": (ttm_rev / mcap).where(ttm_rev > 0), "mcap": mcap})
        tradable = opn.loc[e].reindex(val.index).notna()
        val = val[tradable & (val[["EP", "BP", "SP"]].notna().sum(axis=1) >= 2)]
        pool = val.nlargest(POOL_N, "mcap")
        ranks = pool[["EP", "BP", "SP"]].rank(pct=True)
        pool = pool.assign(score=ranks.mean(axis=1, skipna=True))
        coverage.append({"r": str(r.date()), "with_mcap": int(len(mcap)), "valued": int(len(val)), "pool": int(len(pool))})
        if args.smoke or e_next is None:
            continue
        hot_now = hot_recent.loc[r].reindex(pool.index).fillna(False).astype(bool)
        cand = pool[~hot_now]
        n3, n5 = len(cand) // 3, len(cand) // 5
        port = cand.nlargest(n3, "score").index
        port_noex = pool.nlargest(len(pool) // 3, "score").index
        port_fifth = cand.nlargest(n5, "score").index
        port_drop40 = cand[cand["score"] > cand["score"].quantile(0.4)].index
        ret = (opn.loc[e_next] / opn.loc[e] - 1).reindex(pool.index)
        last_close = close.loc[e:e_next].iloc[:-1].ffill().iloc[-1]
        ret = ret.fillna((last_close / opn.loc[e] - 1).reindex(pool.index))
        b = ret.mean()
        fwd_rank = ret.rank(pct=True)
        ic = float(pool["score"].rank(pct=True).corr(fwd_rank)) if len(pool) > 30 else float("nan")
        large = [s for s in pool.index if s in sp500]
        large_p = [s for s in port if s in sp500]
        w = pd.Series(1.0 / len(port), index=port)
        turn = 0.5 * (w.subtract(prev_p, fill_value=0).abs().sum()) if prev_p is not None else 1.0
        prev_p = w
        periods.append({
            "r": str(r.date()), "P": float(ret.reindex(port).mean()), "B": float(b),
            "P_noex": float(ret.reindex(port_noex).mean()), "P_fifth": float(ret.reindex(port_fifth).mean()),
            "P_drop40": float(ret.reindex(port_drop40).mean()), "turnover": float(turn), "ic": ic,
            "sp500_P": float(ret.reindex(large_p).mean()) if large_p else float("nan"),
            "sp500_B": float(ret.reindex(large).mean()) if large else float("nan"),
            "pool": int(len(pool)), "excluded": int(hot_now.sum()),
        })

    cov = pd.DataFrame(coverage)
    print(f"rebalances {len(rebal)}; pool size min {cov['pool'].min()} / median {int(cov['pool'].median())}; "
          f"stocks with a market cap: median {int(cov['with_mcap'].median())}; valued (2 of 3): median "
          f"{int(cov['valued'].median())}; first {coverage[0]}, last {coverage[-1]}")
    if args.smoke:
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    df = pd.DataFrame(periods)
    df["r"] = pd.to_datetime(df["r"])
    df["ex"] = df["P"] - df["B"]
    df["ex_net"] = df["ex"] - df["turnover"] * COST
    first = df[df["r"] < HALF_SPLIT]["ex"].mean()
    second = df[df["r"] >= HALF_SPLIT]["ex"].mean()
    ann = (1 + df["ex"]).prod() ** (12 / len(df)) - 1
    ann_net = (1 + df["ex_net"]).prod() ** (12 / len(df)) - 1
    t = nw_t(df["ex"].to_numpy())
    pos = float((df["ex"] > 0).mean())
    ok = df["ex"].mean() > 0 and t >= 1.96 and pos >= 0.55 and first > 0 and second > 0 and ann_net > 0
    cum = (1 + df["ex"]).cumprod()
    mdd = float((cum / cum.cummax() - 1).min())
    yearly = df.groupby(df["r"].dt.year)["ex"].apply(lambda x: (1 + x).prod() - 1).round(4).to_dict()

    def line(col):
        x = df[col] - df["B"] if col != "sp500" else df["sp500_P"] - df["sp500_B"]
        return {"mean": float(x.mean()), "nw_t": nw_t(x.to_numpy()), "pos": float((x > 0).mean())}

    out = {"months": len(df), "verdict": "passed" if ok else "not passed",
           "excess_mean": float(df["ex"].mean()), "nw_t": t, "positive_share": pos, "first_half": float(first),
           "second_half": float(second), "annual_gross": float(ann), "annual_net": float(ann_net),
           "turnover_mean": float(df["turnover"].mean()), "max_dd_excess": mdd, "yearly": yearly,
           "rank_ic_mean": float(df["ic"].mean()), "rank_ic_pos": float((df["ic"] > 0).mean()),
           "variants": {"no_exclusion": line("P_noex"), "cheapest_fifth": line("P_fifth"),
                        "drop_dearest_40": line("P_drop40"), "sp500_members": line("sp500")},
           "pool_mean": float(df["pool"].mean()), "excluded_mean": float(df["excluded"].mean()),
           "abs_annual_P": float((1 + df["P"]).prod() ** (12 / len(df)) - 1),
           "abs_annual_B": float((1 + df["B"]).prod() ** (12 / len(df)) - 1)}
    OUTPUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\n{out['verdict'].upper()}: monthly excess {out['excess_mean']:+.2%}, NW t {t:+.2f}, positive {pos:.0%}, "
          f"halves {first:+.2%} / {second:+.2%}, annual {ann:+.2%} gross / {ann_net:+.2%} net, turnover "
          f"{out['turnover_mean']:.0%}, excess max drawdown {mdd:+.1%}")
    print(f"  absolute annual P {out['abs_annual_P']:+.2%} / B {out['abs_annual_B']:+.2%}; pool {out['pool_mean']:.0f}, "
          f"excluded {out['excluded_mean']:.0f} a month; Rank IC {out['rank_ic_mean']:+.4f} ({out['rank_ic_pos']:.0%} positive)")
    print(f"  yearly excess: {yearly}")
    for k, v in out["variants"].items():
        print(f"  {k:18s} {v['mean']:+.2%} NW t {v['nw_t']:+.2f} positive {v['pos']:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
