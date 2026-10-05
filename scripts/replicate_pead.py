r"""Replicating the A-share post-earnings-announcement drift (PEAD) test on US stocks.

Why test this
-------------
Second replication batch (SEC data), second item. In the A-share repo (Macd-Qlib-Analyzer),
earnings_drift_eval.py (2020-01 ~ 2026-09, 278 random A-shares, 20-day percentile from the open after the
disclosure): beats dir t -0.92, misses -0.27 against a permutation threshold of +4.56 -- no drift. A pipeline
check after the run found the surprise is real and priced inside the disclosure window: SUE quintiles 1 ~ 5
returned -0.94% / -0.51% / +0.13% / +0.85% / +1.40% from the close before to the open after.

The US literature found drift for decades (Ball & Brown 1968; Bernard & Thomas 1989), weaker since the 2000s
and mostly in small caps (Chordia et al. 2009; Martineau 2022 argues it is gone for large caps).

Already seen before writing these rules (not part of this test)
---------------------------------------------------------------
- All A-share results above, the A-share script's design and the US literature's direction.
- This repo's replications so far, including the insider results (scripts/replicate_insider.py).
- Data shape only, no SUE and no return computed (2026-10-05, scripts/sec_data.py output):
  XBRL NetIncomeLoss for 2,587 broad companies (forms 10-Q / 10-K): 291k three-month values, 58k six-month,
  55k nine-month, 83k annual; companies with filings 1,304 (2011) -> 1,554 (2015) -> 2,400 (2026).
  8-K filings with item 2.02 (results of operations): 164k for 2,494 companies, 7,100 ~ 10,400 a year
  since 2015. Acceptance times (UTC) peak at 20:00 ~ 22:00 (after the US close) and 10:00 ~ 13:00 (before
  the open).
- The --smoke run (counts only): 82,523 events in 2,421 stocks, 16,802 beats, 16,679 misses, 20,389 from
  10-K quarters; 4,008 (2015 from April) ~ 8,892 (2025) a year.

Definitions (differences from the A-share script are marked *)
--------------------------------------------------------------
    Universe  * broad, one ticker per SEC CIK (highest median dollar volume), survivors only.
    Earnings  * single-quarter net income from XBRL (NetIncomeLoss; ProfitLoss where a company never tags
                it), the first-filed value from the original 10-Q / 10-K (no amendments, no later restated
                comparatives). Three-month values directly; Q4 = annual (10-K) - nine-month year-to-date with
                the same fiscal-year start. A-shares: cumulative net profit differenced within the year.
    SUE         as in A-shares: dNP = quarter net income - the same quarter a year earlier (period end within
                365 +/- 20 days); SUE = dNP / std of the previous 8 dNP (at least 4, current excluded).
                Zero or missing denominators are dropped.
    Groups      as in A-shares: beat = SUE >= the 80th percentile of all SUEs announced in the *previous*
                calendar quarter; miss = SUE <= its 20th percentile (no look-ahead).
    Event day * T = the stock's first session on or after the filing date of the first 8-K with item 2.02
                filed after the period end and no later than the 10-Q / 10-K; no such 8-K -> no event.
                Releases after the close or before the open are public before the T+1 open (A-shares: the
                actual disclosure date).
    Return    * close[T+h] / open[T+1] - 1, |r| > 200% dropped; primary h = 20 as in A-shares.
    Statistic * percentile among all of broad that day, minus 0.5; day mean -> quarter mean (< 5 event days
                dropped) -> t across quarters.
    Period    * events announced 2015-04-01 ~ 2026-08-31 (20-day returns complete by the data end).
    Halves    * 2015Q2 ~ 2021Q2 / 2021Q3 ~ 2026Q3.
    Threshold   one common shift k for all stocks (as in A-shares; earnings seasons cluster), 200 draws,
                97.5th percentile of the per-draw max directional t over the two items.
              * |k| in [130, 600] sessions instead of [30, 600]: a shift near one quarter (about 63 sessions)
                would put the window on the previous announcement, whose surprise is correlated with this one
                (the workflow rule found 2026-10-04: the minimum shift must clear what formed the signal).

Pre-registered criteria (written 2026-10-05, before any SUE or return was computed)
-----------------------------------------------------------------------------------
Family of 2: H1 beat (expected outperformance), H2 miss (expected underperformance). An item is effective when
all hold:
    1. directional t >= the permutation threshold
    2. >= 60% of quarters in the expected direction
    3. both halves in the expected direction

Reported, not used to decide
----------------------------
- 10-day and 60-day holding periods
- the announcement window close[T-1] -> open[T+1] as a within-day percentile, by SUE quintile (the A-share
  pipeline check, registered here in advance)
- annual (10-K) vs quarterly (10-Q) reports; S&P 500 members vs the rest
- only events whose current-quarter value comes from its original filing (first filed <= 120 days after the
  period end)

Admitted limits
---------------
- Survivors only; delisted firms (many after misses) are missing, which hides part of any miss drift.
- XBRL first-filed values may differ slightly from the press release (non-GAAP figures are not used).
- 11.1% of quarter values are first filed more than 120 days after the period end (8.3% of 10-Q quarters, 19%
  of derived Q4s; 1.6% ~ 4.4% since 2022): the original filing did not tag them, a later report's comparative
  column did. The number itself was in the press release on the announcement day; only later restatements
  would leak, which is rare. Kept (as A-shares kept corrected values); the original-filing subset is listed.
  Seen together with a spot check of AAPL / MSFT / F values and dates, before any SUE or return was computed.
- A filing accepted after 17:30 ET carries the next day's filing date: those events start one day late.

Decided in advance
------------------
- Each verdict is recorded with the A-share comparison. No change to this repo's report without the user.
- Changing the SUE definition, the groups or the horizon after the results is a new hypothesis.

Results (2026-10-05; 82,523 announcements in 2,421 stocks, 2015Q2 ~ 2026Q3 = 46 quarters; 200 draws)
---------------------------------------------------------------------------------------------------
Registered verdict: **neither effective** -- the threshold is dir t >= +7.63 (null median +1.93).
                  events  mean     t      same-dir  halves             verdict        | A-share
    H1 beat       16,750  +0.0206  +3.47   72%      +0.0256 / +0.0145  not effective  | dir t -0.92
    H2 miss       16,585  -0.0157  -2.38   70%      -0.0132 / -0.0188  not effective  | dir t -0.27
Listed only:
    10 / 60 days      beat +0.0161 (t +2.51) / +0.0209 (+3.53); miss -0.0151 (-2.34) / -0.0195 (-2.56)
    10-K / 10-Q       beat +0.0330 (+3.21) / +0.0166 (+2.66); miss -0.0039 (-0.36) / -0.0111 (-1.59)
    S&P 500 / rest    beat +0.0405 (+4.15) / +0.0145 (+2.51); miss +0.0035 (+0.41) / -0.0183 (-2.48)
    original filing   beat +0.0194 (+3.17); miss -0.0147 (-2.24)
    window close[T-1] -> open[T+1], percentile by SUE quintile 1 ~ 5: -0.0745 / -0.0278 / +0.0272 / +0.0726
                      / +0.1027 (beat +0.0990, miss -0.0710): the surprise is real and mostly priced at once,
                      as in A-shares
Today's S&P 500 is picked by past success, which flatters its beat drift; read the large-cap split with care.

Found after the run -- the registered null is the wrong design for recurring events. A common shift lands
each firm's events on its *other* quarters, whose 20-day windows often contain an announcement day (the jump
the real events skip by entering at T+1) and the drift of firms that beat again and again. Diagnostics, not
part of the verdict:
    labels shuffled among the same calendar quarter's announcers (timing fixed): family threshold +1.61
        (all announcements together: dir t -0.10, no general post-announcement premium)
    labels shuffled among the same firm's own announcements (firm and timing fixed): per-item null medians
        beat +0.93, miss +0.69; family threshold +2.45; beat +3.47 beyond all 200 draws, miss +2.38 beyond 199
Reading: US beats are followed by drift beyond which firms they are (likely real, as the literature says);
misses are borderline. Unlike A-shares, where the beat direction was negative. Establishing it needs a new
registration with the within-firm label null on data not used here.

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\replicate_pead.py --smoke   # event counts only, no SUE or return values
    .\.venv\Scripts\python.exe scripts\replicate_pead.py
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

from replicate_insider import forward, load_prices, one_ticker_per_cik  # noqa: E402
from sec_data import SEC_DIR  # noqa: E402
from skill_eval import QLIB_DATA_DIR, daily_event_mean, directional_t, quarter_stats  # noqa: E402

OUTPUT = REPO / "docs" / "replicate_pead.json"
EVENT_START, EVENT_END = pd.Timestamp("2015-04-01"), pd.Timestamp("2026-08-31")
PRIMARY, LISTED = 20, (10, 60)
SUE_WINDOW, SUE_MIN = 8, 4
BEAT_Q, MISS_Q = 0.8, 0.2
DRAWS, SIG, MIN_SHARE = 200, 0.025, 0.60
MIN_SHIFT, MAX_SHIFT = 130, 600
SEED = 20261005
ITEMS = {"H1_beat": +1, "H2_miss": -1}
ASHARE = {"H1_beat": "dir t -0.92, not effective", "H2_miss": "dir t -0.27, not effective"}


def quarterly_net_income() -> pd.DataFrame:
    f = pd.read_parquet(SEC_DIR / "facts.parquet")
    f = f[f["concept"].isin(["NetIncomeLoss", "ProfitLoss"]) & f["form"].isin(["10-Q", "10-K"])
          & (f["unit"] == "USD") & f["start"].notna()].copy()
    has_ni = set(f.loc[f["concept"] == "NetIncomeLoss", "cik"])
    f = f[(f["concept"] == "NetIncomeLoss") | ~f["cik"].isin(has_ni)]
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c])
    f["days"] = (f["end"] - f["start"]).dt.days
    f = f.sort_values("filed").drop_duplicates(["cik", "start", "end"], keep="first")
    q = f[f["days"].between(80, 100)][["cik", "end", "val", "filed", "form"]]
    ytd9 = f[f["days"].between(260, 290)][["cik", "start", "val"]].rename(columns={"val": "v9"})
    fy = f[f["days"].between(350, 380) & (f["form"] == "10-K")][["cik", "start", "end", "val", "filed", "form"]]
    q4 = fy.merge(ytd9, on=["cik", "start"])
    q4["val"] = q4["val"] - q4["v9"]
    q4 = q4[["cik", "end", "val", "filed", "form"]]
    q4 = q4.merge(q[["cik", "end"]], on=["cik", "end"], how="left", indicator=True)
    q4 = q4[q4["_merge"] == "left_only"].drop(columns="_merge")
    out = pd.concat([q, q4], ignore_index=True).sort_values(["cik", "end"])
    return out.drop_duplicates(["cik", "end"], keep="first").reset_index(drop=True)


def add_sue(q: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in q.groupby("cik", sort=False):
        g = g.sort_values("end").reset_index(drop=True)
        ends = g["end"].to_numpy()
        prev = np.full(len(g), np.nan)
        for i, e in enumerate(ends):
            lag = (e - ends[:i]).astype("timedelta64[D]").astype(int)
            hit = np.flatnonzero(np.abs(lag - 365) <= 20)
            if len(hit):
                prev[i] = g["val"].iat[hit[-1]]
        g["dnp"] = g["val"] - prev
        scale = g["dnp"].shift(1).rolling(SUE_WINDOW, min_periods=SUE_MIN).std()
        g["sue"] = g["dnp"] / scale.where(scale > 0)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def announcement_dates(q: pd.DataFrame) -> pd.Series:
    fl = pd.read_parquet(SEC_DIR / "filings.parquet")
    k8 = fl[(fl["form"] == "8-K") & fl["items"].fillna("").str.contains("2.02", regex=False)].copy()
    k8["date"] = pd.to_datetime(k8["filingDate"])
    by_cik = {c: np.sort(g["date"].to_numpy()) for c, g in k8.groupby("cik")}
    out = []
    for cik, end, filed in zip(q["cik"], q["end"], q["filed"]):
        d = by_cik.get(cik)
        if d is None:
            out.append(pd.NaT)
            continue
        i = np.searchsorted(d, np.datetime64(end) + np.timedelta64(1, "D"))
        out.append(d[i] if i < len(d) and d[i] <= np.datetime64(filed) else pd.NaT)
    return pd.Series(out, index=q.index, dtype="datetime64[ns]")


def build_events(cik_to_sym: dict[int, str]) -> pd.DataFrame:
    q = add_sue(quarterly_net_income())
    q = q[q["cik"].isin(cik_to_sym)]
    q["ann"] = announcement_dates(q)
    ev = q.dropna(subset=["sue", "ann"]).copy()
    ev = ev[np.isfinite(ev["sue"])]
    ev["aq"] = ev["ann"].dt.to_period("Q")
    cut = ev.groupby("aq")["sue"].quantile([MISS_Q, BEAT_Q]).unstack()
    cut.index = cut.index + 1  # thresholds from the previous calendar quarter
    ev = ev.join(cut, on="aq")
    ev["H1_beat"] = ev["sue"] >= ev[BEAT_Q]
    ev["H2_miss"] = ev["sue"] <= ev[MISS_Q]
    ev["symbol"] = ev["cik"].map(cik_to_sym)
    return ev[(ev["ann"] >= EVENT_START) & (ev["ann"] <= EVENT_END) & ev[BEAT_Q].notna()]


def place(ev: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Own-calendar event row T for each event (first valid session on or after the announcement)."""
    valid = close.notna().to_numpy()
    col = {s: j for j, s in enumerate(close.columns)}
    idx = close.index.to_numpy()
    rows = []
    for sym, g in ev.groupby("symbol"):
        j = col.get(sym)
        if j is None:
            continue
        own = np.flatnonzero(valid[:, j])
        pos = np.searchsorted(idx[own], g["ann"].to_numpy())
        ok = pos < len(own)
        sub = g[ok].copy()
        sub["row"], sub["col"] = own[pos[ok]], j
        sub["prev_row"] = np.where(pos[ok] > 0, own[np.maximum(pos[ok] - 1, 0)], -1)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DATA_DIR, region=REG_US, logging_level=logging.ERROR)
    prices = load_prices()
    cik_to_sym = one_ticker_per_cik(prices)
    symbols = sorted(set(cik_to_sym.values()))
    close_all = pd.DataFrame({s: prices[s]["close"] for s in prices}).sort_index()
    close = close_all[symbols]
    ev = place(build_events(cik_to_sym), close)
    print(f"events {len(ev)} ({ev['symbol'].nunique()} stocks), beats {int(ev['H1_beat'].sum())}, "
          f"misses {int(ev['H2_miss'].sum())}; announced {ev['ann'].min().date()} ~ {ev['ann'].max().date()}; "
          f"10-K {int((ev['form'] == '10-K').sum())}")
    print("events per year:", ev["ann"].dt.year.value_counts().sort_index().to_dict())
    if args.smoke:
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides. Read that file.")
        return 1

    dates = close.index
    shape = close.shape
    mats = {}
    for name in ITEMS:
        m = np.zeros(shape, dtype=bool)
        sub = ev[ev[name]]
        m[sub["row"].to_numpy(), sub["col"].to_numpy()] = True
        mats[name] = m
    pct = {}
    for h in (PRIMARY, *LISTED):
        ret = forward(prices, h, close_all.index)
        pct[h] = (ret.rank(axis=1, pct=True) - 0.5)[symbols].to_numpy(float)
    P = pct[PRIMARY]
    quarters = dates.to_period("Q").to_numpy()
    valid = close.notna().to_numpy()
    spans = []
    for j in range(valid.shape[1]):
        idx = np.flatnonzero(valid[:, j])
        spans.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0))

    def stats(flags, values=P, direction=1):
        return quarter_stats(pd.Series(daily_event_mean(values, flags), index=dates), direction)

    rng = np.random.default_rng(SEED)
    ks = rng.integers(MIN_SHIFT, MAX_SHIFT + 1, size=DRAWS) * rng.choice([-1, 1], size=DRAWS)
    stack = np.stack([mats[n] for n in ITEMS], axis=2)
    null = []
    for k in ks:
        sh = np.zeros_like(stack)
        for j, (lo, hi) in enumerate(spans):
            if hi - lo > 1:
                sh[lo:hi, j] = np.roll(stack[lo:hi, j], int(k), axis=0)
        null.append(max(directional_t(daily_event_mean(P, sh[:, :, i]), quarters, d)
                        for i, d in enumerate(ITEMS.values())))
    fin = [x for x in null if np.isfinite(x)]
    thr = float(np.quantile(fin, 1 - SIG))

    from qlib.data import D

    sp500 = set(D.list_instruments(D.instruments("sp500"), as_list=True))
    large = np.array([s in sp500 for s in symbols])
    is10k = np.zeros(shape, dtype=bool)
    sub = ev[ev["form"] == "10-K"]
    is10k[sub["row"].to_numpy(), sub["col"].to_numpy()] = True
    original = np.zeros(shape, dtype=bool)
    sub = ev[(ev["filed"] - ev["end"]).dt.days <= 120]
    original[sub["row"].to_numpy(), sub["col"].to_numpy()] = True

    out = {"threshold": thr, "null_median": float(np.median(fin)), "events": int(len(ev)), "items": {}}
    for name, d in ITEMS.items():
        m = mats[name]
        s = stats(m, direction=d)
        ok = (s.get("directional_t") is not None and s["directional_t"] >= thr and s["share_in_direction"] >= MIN_SHARE
              and d * s["first_half_mean"] > 0 and d * s["second_half_mean"] > 0)
        out["items"][name] = {"events": int(m.sum()), "stats": s, "verdict": "effective" if ok else "not effective",
                              **{f"h{h}": stats(m, pct[h], d) for h in LISTED},
                              "annual": stats(m & is10k, direction=d), "quarterly": stats(m & ~is10k, direction=d),
                              "sp500": stats(m & large[None, :], direction=d),
                              "rest": stats(m & ~large[None, :], direction=d),
                              "original_filing": stats(m & original, direction=d)}

    # announcement window close[T-1] -> open[T+1], within-day percentile, by SUE quintile (listed only)
    opn = pd.DataFrame({s: prices[s]["open"] for s in prices}).reindex(close_all.index)
    win = opn.shift(-1) / close_all.shift(1) - 1
    wpct = (win.rank(axis=1, pct=True) - 0.5)[symbols].to_numpy(float)
    ev["window_pct"] = wpct[ev["row"].to_numpy(), ev["col"].to_numpy()]
    ev["quintile"] = ev.groupby(ev["ann"].dt.to_period("Q"))["sue"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    out["window_by_quintile"] = ev.groupby("quintile")["window_pct"].mean().round(4).to_dict()
    out["window_beat_miss"] = {"beat": float(ev.loc[ev["H1_beat"], "window_pct"].mean()),
                               "miss": float(ev.loc[ev["H2_miss"], "window_pct"].mean())}
    OUTPUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    def fmt(s):
        return f"n/a ({s.get('quarters', 0)} q)" if s.get("t") is None else f"{s['mean']:+.4f} t {s['t']:+.2f}"

    print(f"\nthreshold dir t >= {thr:+.2f} (null median {np.median(fin):+.2f}), primary h = {PRIMARY}")
    for name, e in out["items"].items():
        s = e["stats"]
        print(f"  {name}: events {e['events']:6d}  {fmt(s)}  dir t {s['directional_t']:+.2f}  "
              f"{s['share_in_direction']:.0%} of {s['quarters']} q  halves {s['first_half_mean']:+.4f} / "
              f"{s['second_half_mean']:+.4f}  {e['verdict']}  | A-share {ASHARE[name]}")
        print(f"      10d {fmt(e['h10'])} | 60d {fmt(e['h60'])} | 10-K {fmt(e['annual'])} | 10-Q {fmt(e['quarterly'])}"
              f" | S&P 500 {fmt(e['sp500'])} | rest {fmt(e['rest'])} | original filing {fmt(e['original_filing'])}")
    print(f"  window close[T-1] -> open[T+1] percentile by SUE quintile: {out['window_by_quintile']}; "
          f"beat {out['window_beat_miss']['beat']:+.4f}, miss {out['window_beat_miss']['miss']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
