r"""Replicating the A-share insider tests on US stocks: open-market buys and sells reported on Form 4.

Why test this
-------------
Second replication batch (SEC data), first item. In the A-share repo (Macd-Qlib-Analyzer):

  insider_selling_veto.py (2020-01 ~ 2026-09, 300 random A-shares, 10-day percentile):
    H1 major-holder selling  t -0.44 (threshold -2.25)  not effective
    H2 management selling    t -3.08, 18/25 quarters negative, halves -0.043 / -0.014  EFFECTIVE (weak veto)
  insider_buying_eval.py (same design, threshold +2.36):
    H1 major-holder buying   t -0.57   not effective
    H2 management buying     t +0.00   not effective
Reading there: A-share insider trading is asymmetric -- management *selling* carries information, buying
does not (buying is often a price-support pledge; management buys are tiny).

The US literature says the opposite asymmetry: insider purchases predict higher returns, mostly in small
caps; sales carry little (Lakonishok & Lee 2001; Jeng, Metrick & Zeckhauser 2003; Cohen, Malloy & Pomorski
2012). If the A-share pattern is A-share-specific, the US should show buys working and sells not.

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share results above, both A-share scripts' designs, and the US literature's direction.
- This repo's first replication batch (reversal, overheating, market cold, risk rules, chart patterns).
- Data shape only, no returns (2026-10-05, SEC Insider Transactions Data Sets 2014q1 ~ 2026q2, filtered to
  broad issuers by scripts/sec_data.py): 874,772 P/S rows (S 727k, P 148k); Form 4 862k, 4/A 9k, Form 5 3k.
  Roles: director or officer 777k rows, 10% owner 180k, both 117k, "other" only 35k. Filing lag median
  2 days, 90% within 4. Issuer-days per year (Form 4): buys by management 2,600 ~ 4,800, by 10% owners
  420 ~ 1,240; sells by management 10,600 ~ 22,300, by 10% owners 1,100 ~ 3,000. 2,768 issuers.
- The --smoke run (counts only): 2,978 tickers kept; events after the cooldown S-H1 8,314 (1,179 stocks),
  S-H2 79,148 (2,584), P-H1 3,504 (861), P-H2 22,641 (2,516).

Definitions (differences from the A-share scripts are marked *)
---------------------------------------------------------------
    Universe  * broad (3000 current US stocks, survivors), one ticker per SEC CIK (the one with the highest
                median dollar volume; drops second share classes, issuer notes and ETNs). A-shares: a 300-stock
                random sample incl. later delistings.
    Rows        Form 4 only (amendments and Form 5 dropped); transaction code P = open-market or private
                purchase, S = open-market or private sale (grants, option exercises, tax withholding, gifts
                excluded) -- the counterpart of the A-share "secondary market" filter.
    Roles       H1 major holder = a reporting owner who is a 10% owner; H2 management = a reporting owner who is
                a director or an officer. One person can be both (A-shares: the same person often appears in
                both tables), so H1 and H2 overlap; the permutation keeps that.
    Event day * T = the Form 4 filing date, or the stock's next session if it did not trade that day (A-shares:
                announcement date for holders, change date + 2 sessions for management, which had no filing
                date). Same stock, same hypothesis, < 20 sessions after the last kept event -> not counted.
    Period    * signal days 2015-04-01 ~ 2026-06-30 (insider data from 2014-01 serves the cooldown look-back).
    Return    * close[T+10] / open[T+1] - 1, |r| > 200% dropped (no limit-up rule in the US).
    Statistic * percentile of that return among all of broad that day, minus 0.5; day mean over events ->
                quarter mean (< 5 event days dropped) -> t across quarters.
    Halves    * 2015Q2 ~ 2021Q2 / 2021Q3 ~ 2026Q2 (this repo's split).

Two families, as in A-shares (each its own registration there):
    Selling   S-H1 holder sells, S-H2 management sells; expected direction negative.
    Buying    P-H1 holder buys,  P-H2 management buys;  expected direction positive.
    Threshold per family: event flags of each stock shifted circularly within its span by its own k
              (+/-[30, 600] sessions, both items together), 200 draws, 97.5th percentile of the per-draw max
              directional t over the family's two items. (Events carry no price look-back, so the
              common-shift leak does not apply; per-stock k dilutes it anyway.)

Pre-registered criteria (written 2026-10-05, before any US insider-event return was computed)
---------------------------------------------------------------------------------------------
An item is effective when all hold:
    1. directional t >= its family's permutation threshold
    2. >= 60% of quarters in the expected direction
    3. both halves in the expected direction
Otherwise not effective. No data gate: the SEC data sets are complete by construction.

Reported, not used to decide
----------------------------
- 20-day holding period; H1 or H2 (any) per family
- S&P 500 members vs the rest of broad
- transaction value (shares x price, summed over the filing day) above vs below the item's median

Admitted limits
---------------
- Survivors only: firms whose insiders bought and that later failed are missing (flatters buys); firms whose
  insiders sold before a collapse are missing (hides sells). Both push towards the literature's asymmetry.
- Many US sales are pre-scheduled 10b5-1 plan sales; the flag exists only from 2023, so it is not used.
- Private purchases and sales share codes P / S with open-market trades.

Decided in advance
------------------
- Each item effective / not effective is recorded in this repo's ledger with the A-share comparison.
  No change to this repo's daily report without the user (it has no insider section today).
- Changing the horizon, roles, size cut-offs or adding 10b5-1 filtering after the results is a new hypothesis.

Results (2026-10-05; 2,978 stocks, 2015Q2 ~ 2026Q2 = 45 quarters; 200 draws per family)
---------------------------------------------------------------------------------------
**The A-share asymmetry is reversed: in the US the buys carry information and management sells do not.**
                         events  mean     t      dir t  same-dir  halves             verdict     | A-share
  selling (threshold +0.62, null median -0.89)
    S-H1 holder sells     8,314  -0.0082  -1.70  +1.70   69%     -0.0027 / -0.0150  effective   | t -0.44, not
    S-H2 management sells 79,148 -0.0003  -0.13  +0.13   51%     +0.0014 / -0.0023  not effect. | t -3.08, EFFECTIVE
  buying (threshold +0.87, null median -0.65)
    P-H1 holder buys      3,504  +0.0275  +3.98  +3.98   64%     +0.0393 / +0.0127  effective   | t -0.57, not
    P-H2 management buys 22,641  +0.0116  +3.34  +3.34   71%     +0.0078 / +0.0163  effective   | t +0.00, not

Listed only:
    20-day          S-H1 -0.0051 (t -0.77)  S-H2 -0.0006 (-0.22)  P-H1 +0.0144 (+2.02)  P-H2 +0.0094 (+2.94)
    S&P 500 / rest  S-H1 +0.0271 (+2.42) / -0.0130 (-2.83)      S-H2 +0.0158 (+3.77) / -0.0076 (-3.33)
                    P-H1 +0.0209 (+0.88) / +0.0273 (+3.77)      P-H2 +0.0134 (+2.52) / +0.0106 (+2.75)
    trade value     S-H1 >= $3.7M +0.0031 / below -0.0134 (t -2.78)   S-H2 >= $422k +0.0030 / below -0.0035
                    P-H1 >= $1.0M +0.0337 (t +3.71) / below +0.0223   P-H2 >= $78k +0.0142 / below +0.0101
    any             selling -0.0009 (t -0.50); buying +0.0136 (t +4.15)
Sells split by size: outside the S&P 500 they are followed by underperformance (management t -3.33, close to
the A-share t -3.08); inside it, by outperformance. Pooled, management sells say nothing.

Found after the run -- the registered null is the wrong design. The A-share insider scripts shift every
stock by one common k, which keeps insider waves together (e.g. the March 2020 buying); this script gave each
stock its own k, which breaks the waves up and narrows the null (per-item sd 0.7 ~ 0.9 against 1.0 ~ 2.5), so
the registered thresholds (+0.62 / +0.87) are too low. Diagnostics, not part of the verdict: a common shift
as in A-shares gives +1.49 / +1.79; a common shift with |k| >= 130 (never into the price run that may have
prompted the trade) gives +1.49 / +1.91. Every verdict is the same under all three nulls. The buys clear
any of them by far; holder sells (+1.70) clear the common-shift thresholds only narrowly, with raw t -1.70,
because holder-sold stocks do better than average on random dates (null medians -0.33 ~ -0.89).

Forward review (written 2026-10-05, when the daily report gained the section; no forward data exists yet)
--------------------------------------------------------------------------------------------------------
On 2026-10-05 the user put "Recent Insider Buying" into the daily report (us_insider.py): S&P 500 companies
with open-market buys by directors / officers or 10% owners in the last 10 EDGAR days, shown, never scored.
    Events     what the section shows: Form 4 code P by a director, officer or 10% owner (H1 or H2), issuer in
               the S&P 500 (qlib's sp500 list at review time), same event day and 20-session cooldown as above
    Signal days 2026-10-06 ~ --forward-end
    Statistic  each day, the mean 10-day within-day percentile (broad, minus 0.5) of that day's events;
               Newey-West t over those days (lag 9, the overlap of 10-day returns)
    Event days < 40                      -> no verdict; review again a quarter later
    mean > 0 and NW t >= 1.96            -> keep the section
    mean <= 0                            -> remove the section
    otherwise (positive, not significant) -> without --final: extend by a quarter; with --final: keep
               (the direction holds and the historical test passed)
Before reviewing, refresh both inputs past --forward-end: the SEC data (scripts/sec_data.py insider, which
stops at the last published quarter) and the qlib broad prices (10 sessions beyond --forward-end).

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\replicate_insider.py --smoke   # event counts only, no returns
    .\.venv\Scripts\python.exe scripts\replicate_insider.py
    .\.venv\Scripts\python.exe scripts\replicate_insider.py --forward-end 2027-03-31 [--final]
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

from sec_data import SEC_DIR, broad_ciks  # noqa: E402
from skill_eval import (  # noqa: E402
    MAX_ABS_RETURN, QLIB_DATA_DIR, daily_event_mean, directional_t, quarter_stats, shift_within_spans,
)

OUTPUT = REPO / "docs" / "replicate_insider.json"
DATA_START = "2015-01-01"
SIGNAL_START = pd.Timestamp("2015-04-01")
SIGNAL_END = pd.Timestamp("2026-06-30")
COOLDOWN = 20
HORIZON, LONG = 10, 20
DRAWS, SIG, MIN_SHARE = 200, 0.025, 0.60
SEED = 20261005
FAMILIES = {"selling": ("S", -1), "buying": ("P", +1)}
ASHARE = {"S_H1": "t -0.44, not effective", "S_H2": "t -3.08, EFFECTIVE",
          "P_H1": "t -0.57, not effective", "P_H2": "t +0.00, not effective"}
FORWARD_START = pd.Timestamp("2026-10-06")
FORWARD_LAG, FORWARD_MIN_DAYS = 9, 40


def load_prices() -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(D.instruments("broad"), ["$open", "$close", "$volume"], start_time=DATA_START)
    frame.columns = ["open", "close", "volume"]
    out = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["open", "close"])
        if len(sub) > 200:
            out[str(symbol)] = sub
    return out


def one_ticker_per_cik(prices: dict[str, pd.DataFrame]) -> dict[int, str]:
    best: dict[int, tuple[float, str]] = {}
    for sym, cik in broad_ciks().items():
        p = prices.get(sym)
        if p is None:
            continue
        dv = float((p["close"] * p["volume"]).median())
        if cik not in best or dv > best[cik][0]:
            best[cik] = (dv, sym)
    return {cik: sym for cik, (_, sym) in best.items()}


def load_events(cik_to_sym: dict[int, str]) -> pd.DataFrame:
    d = pd.read_parquet(SEC_DIR / "insider_ps.parquet")
    d = d[d["DOCUMENT_TYPE"] == "4"].copy()
    d["cik"] = pd.to_numeric(d["ISSUERCIK"], errors="coerce")
    d["symbol"] = d["cik"].map(cik_to_sym)
    d = d[d["symbol"].notna()]
    d["fdate"] = pd.to_datetime(d["FILING_DATE"], format="%d-%b-%Y")
    rel = d["relationship"].fillna("")
    d["holder"] = rel.str.contains("TenPercentOwner")
    d["mgmt"] = rel.str.contains("Director") | rel.str.contains("Officer")
    d["value"] = pd.to_numeric(d["TRANS_SHARES"], errors="coerce") * pd.to_numeric(d["TRANS_PRICEPERSHARE"],
                                                                                 errors="coerce")
    rows = []
    for code, _ in FAMILIES.values():
        sub = d[d["TRANS_CODE"] == code]
        for role, col in (("H1", "holder"), ("H2", "mgmt")):
            g = sub[sub[col]].groupby(["symbol", "fdate"])["value"].sum().reset_index()
            g["item"] = f"{code}_{role}"
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def event_matrix(events: pd.DataFrame, item: str, close: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """[day x stock] flags after the own-calendar shift and the cooldown; plus the event's trade value."""
    flags = np.zeros(close.shape, dtype=bool)
    value = np.full(close.shape, np.nan)
    col = {s: j for j, s in enumerate(close.columns)}
    valid = close.notna().to_numpy()
    sub = events[events["item"] == item].sort_values("fdate")
    for sym, g in sub.groupby("symbol"):
        j = col.get(sym)
        if j is None:
            continue
        own = np.flatnonzero(valid[:, j])
        if not len(own):
            continue
        pos = np.searchsorted(close.index.to_numpy()[own], g["fdate"].to_numpy())
        last = -10 ** 9
        for p, v in zip(pos, g["value"].to_numpy()):
            if p >= len(own) or p - last < COOLDOWN:
                continue
            last = p
            flags[own[p], j] = True
            value[own[p], j] = v
    return flags, value


def forward(prices: dict[str, pd.DataFrame], h: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    cols = {}
    for s, p in prices.items():
        r = p["close"].shift(-h) / p["open"].shift(-1) - 1
        cols[s] = r.where(r.abs() <= MAX_ABS_RETURN)
    return pd.DataFrame(cols).reindex(index)


def nw_mean_t(x: np.ndarray, lag: int) -> float:
    """t of the mean with a Newey-West (Bartlett) variance."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan")
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def forward_review(end: pd.Timestamp, final: bool, prices: dict[str, pd.DataFrame],
                   cik_to_sym: dict[int, str]) -> int:
    """The registered forward review of the daily report's insider-buying section."""
    from qlib.data import D

    events = load_events(cik_to_sym)
    if events["fdate"].max() < end:
        print(f"SEC data ends {events['fdate'].max().date()}, before {end.date()}: run scripts/sec_data.py insider "
              "once that quarter is published")
        return 1
    symbols = sorted(set(cik_to_sym.values()))
    close_all = pd.DataFrame({s: prices[s]["close"] for s in prices}).sort_index()
    if (close_all.index > end).sum() < HORIZON + 1:
        print(f"prices end {close_all.index[-1].date()}: refresh the qlib broad data past {end.date()} + 10 sessions")
        return 1
    close = close_all[symbols]
    flags = event_matrix(events, "P_H1", close)[0] | event_matrix(events, "P_H2", close)[0]
    sp500 = set(D.list_instruments(D.instruments("sp500"), as_list=True))
    large = np.array([s in sp500 for s in symbols])
    keep = (close.index >= FORWARD_START) & (close.index <= end)
    flags = flags[keep] & large[None, :]
    ret = forward(prices, HORIZON, close_all.index)
    pct = (ret.rank(axis=1, pct=True) - 0.5)[symbols].loc[close.index[keep]].to_numpy(float)
    daily = daily_event_mean(pct, flags)
    daily = daily[np.isfinite(daily)]
    n, mean, t = len(daily), float(np.mean(daily)) if len(daily) else float("nan"), nw_mean_t(daily, FORWARD_LAG)
    print(f"forward {FORWARD_START.date()} ~ {end.date()}: S&P 500 buy events {int(flags.sum())}, event days {n}, "
          f"mean percentile {mean:+.4f}, NW t {t:+.2f}")
    if n < FORWARD_MIN_DAYS:
        verdict = f"no verdict: {n} event days < {FORWARD_MIN_DAYS}; review again a quarter later"
    elif mean > 0 and t >= 1.96:
        verdict = "keep the section"
    elif mean <= 0:
        verdict = "remove the section"
    else:
        verdict = "keep the section (final review)" if final else "extend the review by a quarter"
    print(verdict)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--forward-end", type=pd.Timestamp, default=None)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices()
    cik_to_sym = one_ticker_per_cik(prices)
    if args.forward_end is not None:
        return forward_review(args.forward_end, args.final, prices, cik_to_sym)
    events = load_events(cik_to_sym)
    symbols = sorted(set(cik_to_sym.values()))
    close_all = pd.DataFrame({s: prices[s]["close"] for s in prices}).sort_index()
    close = close_all[symbols]
    items = [f"{c}_{r}" for c, _ in FAMILIES.values() for r in ("H1", "H2")]
    mats, vals = {}, {}
    for it in items:
        mats[it], vals[it] = event_matrix(events, it, close)
    keep = (close.index >= SIGNAL_START) & (close.index <= SIGNAL_END)
    dates = close.index[keep]
    for it in items:
        mats[it], vals[it] = mats[it][keep], vals[it][keep]
    print(f"broad tickers kept {len(symbols)} (one per CIK); signal days {dates[0].date()} ~ {dates[-1].date()}")
    for it in items:
        print(f"  {it}: events {int(mats[it].sum())}, stocks {int(mats[it].any(axis=0).sum())}")
    if args.smoke:
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    pct = {}
    for h in (HORIZON, LONG):
        ret = forward(prices, h, close_all.index)
        pct[h] = (ret.rank(axis=1, pct=True) - 0.5)[symbols].loc[dates].to_numpy(float)
    P = pct[HORIZON]
    quarters = dates.to_period("Q").to_numpy()
    valid = close.loc[dates].notna().to_numpy()
    spans = []
    for j in range(valid.shape[1]):
        idx = np.flatnonzero(valid[:, j])
        spans.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0))
    sp500 = set()
    from qlib.data import D

    sp500 = set(D.list_instruments(D.instruments("sp500"), as_list=True))
    large = np.array([s in sp500 for s in symbols])

    def stats(flags, values=P, direction=1):
        return quarter_stats(pd.Series(daily_event_mean(values, flags), index=dates), direction)

    out = {"symbols": len(symbols), "days": [str(dates[0].date()), str(dates[-1].date())], "families": {}}
    rng = np.random.default_rng(SEED)
    for fam, (code, direction) in FAMILIES.items():
        names = [f"{code}_H1", f"{code}_H2"]
        stack = np.stack([mats[n] for n in names], axis=2)
        null = []
        for _ in range(DRAWS):
            sh = shift_within_spans(stack, spans, rng)
            null.append(max(directional_t(daily_event_mean(P, sh[:, :, i]), quarters, direction)
                            for i in range(len(names))))
        fin = [x for x in null if np.isfinite(x)]
        thr = float(np.quantile(fin, 1 - SIG))
        res = {"threshold": thr, "null_median": float(np.median(fin)), "items": {}}
        for n in names:
            f = mats[n]
            s = stats(f, direction=direction)
            ok = (s.get("directional_t") is not None and s["directional_t"] >= thr
                  and s["share_in_direction"] >= MIN_SHARE
                  and direction * s["first_half_mean"] > 0 and direction * s["second_half_mean"] > 0)
            v = vals[n]
            med = np.nanmedian(v[f])
            res["items"][n] = {
                "events": int(f.sum()), "stats": s, "verdict": "effective" if ok else "not effective",
                "h20": stats(f, pct[LONG], direction),
                "sp500": stats(f & large[None, :], direction=direction),
                "rest": stats(f & ~large[None, :], direction=direction),
                "big_value": stats(f & (v >= med), direction=direction),
                "small_value": stats(f & (v < med), direction=direction),
                "median_value": float(med),
            }
        res["any"] = stats(mats[names[0]] | mats[names[1]], direction=direction)
        out["families"][fam] = res

    OUTPUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    def fmt(s):
        if s.get("t") is None:
            return f"n/a ({s.get('quarters', 0)} q)"
        return f"{s['mean']:+.4f} t {s['t']:+.2f}"

    for fam, res in out["families"].items():
        print(f"\n[{fam}] threshold dir t >= {res['threshold']:+.2f} (null median {res['null_median']:+.2f})")
        for n, e in res["items"].items():
            s = e["stats"]
            if s.get("t") is None:
                print(f"  {n}: events {e['events']:6d}  {fmt(s)}  {e['verdict']}  | A-share {ASHARE[n]}")
                continue
            print(f"  {n}: events {e['events']:6d}  {fmt(s)}  dir t {s['directional_t']:+.2f}  "
                  f"{s['share_in_direction']:.0%} of {s['quarters']} q  halves {s['first_half_mean']:+.4f} / "
                  f"{s['second_half_mean']:+.4f}  {e['verdict']}  | A-share {ASHARE[n]}")
            print(f"      20d {fmt(e['h20'])} | S&P 500 {fmt(e['sp500'])} | rest {fmt(e['rest'])} | "
                  f"value >= ${e['median_value']:,.0f} {fmt(e['big_value'])} | below {fmt(e['small_value'])}")
        print(f"  any: {fmt(res['any'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
