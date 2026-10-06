r"""PEAD backfill falsification (pead-us-backfill): beat / miss drift on 2011-01 ~ 2015-03, before the original test.

Registered in research_ledger.jsonl (pead-us-backfill, 2026-10-05) before any
of this data was computed; this script implements that entry. In short:

    Data       announcements 2011-01-01 ~ 2015-03-31, which scripts/replicate_pead.py
               did not use (it starts 2015-04). SEC XBRL and 8-K item 2.02 from
               scripts/sec_data.py (cache/sec), prices from a store of every
               current listing since 2009 (us_data_2009).
    Universe   the point-in-time liquidity ranking of pit-universe-retest
               (scripts/pit_universe.py: each month end, >= 250 sessions, median
               close >= $5, top 3000 by median dollar volume), restricted to
               today's listings -- survivorship stays. An event counts only if its
               stock is a member on the event day; returns are ranked among that
               day's members.
    Events     as replicate_pead.py (imported, not restated): single-quarter net
               income, SUE vs the previous 8 year-on-year changes (>= 4), beat /
               miss = top / bottom 20% of the previous calendar quarter's SUEs,
               event day = first session on or after the 8-K item 2.02.
    Return     close[T+20] / open[T+1] - 1, within-day percentile among members
               minus 0.5; day mean -> quarter mean (< 5 event days dropped) -> t.
    Null       labels shuffled among the same firm's own announcements in the
               period (firm and timing fixed), 200 draws, threshold = 97.5th
               percentile of the per-draw max directional t over beat and miss.
    Criteria   per item, all of: directional t >= threshold; >= 60% of quarters in
               the expected direction; both halves (2011Q1 ~ 2013Q1 / 2013Q2 ~
               2015Q1) in the expected direction.
    Reading    beat -- survivorship favours a pass, so a fail closes the beat line
               and a pass only means "not contradicted"; miss -- survivorship
               works against a pass, so a pass is real support and a fail closes
               nothing. pead-us-forward stays the confirmation either way.

Known before running, not part of the registration: the PIT $5 rule reads
adjusted closes, which later reverse splits inflate (found 2026-10-06 in the
ML work), so some collapsed penny stocks may be members. Reported, not fixed.

Results (2026-10-06; 16,801 events in 1,582 stocks, 17 quarters, 200 draws)
---------------------------------------------------------------------------
Threshold dir t >= +3.16 (within-firm null, median +1.79).

    item      events  mean     dir t  quarters  halves             verdict
    H1 beat    3,512  +0.0290  +2.48    71%     +0.0146 / +0.0451  not effective
    H2 miss    3,389  +0.0010  -0.09    53%     +0.0170 / -0.0171  not effective

Reading, as registered: the beat failed although survivorship favoured it,
so the beat line closes and pead-us-forward's beat item is moot. It failed
on the t bar alone (same direction and a size at least as large as in
2015-2026, 71% of quarters, both halves positive) with only 17 quarters --
low power, recorded as context, not as a reason to reopen. The miss failed,
which closes nothing; pead-us-forward's miss item stays.

Usage (run as a file)
---------------------
    .\.venv\Scripts\python.exe scripts\pead_backfill.py --smoke   # event counts only
    .\.venv\Scripts\python.exe scripts\pead_backfill.py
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

import replicate_pead as rp  # noqa: E402
import sec_data  # noqa: E402
from replicate_insider import forward, one_ticker_per_cik  # noqa: E402

QLIB_DIR = str(Path.home() / ".qlib" / "qlib_data" / "us_data_2009")
# SEC data for every current listing, not only today's broad 3000 (which would
# drop the firms that later fell out of the top 3000 and bring back the
# future-liquidity selection): built by
#   SEC_USER_AGENT=... python scripts/sec_data.py filings|facts
#       --universe-file <us_data_2009>/instruments/all_listed.txt --out-dir cache/sec_all
SEC_ALL = REPO / "cache" / "sec_all"
OUTPUT = REPO / "docs" / "pead_backfill.json"
EVENT_START, EVENT_END = pd.Timestamp("2011-01-01"), pd.Timestamp("2015-03-31")
HALF_SPLIT = pd.Period("2013Q2")
DRAWS, SIG, MIN_SHARE, MIN_EVENT_DAYS = 200, 0.025, 0.60, 5
SEED = 20261006
ITEMS = {"H1_beat": +1, "H2_miss": -1}


def load_prices() -> dict[str, pd.DataFrame]:
    from qlib.data import D

    frame = D.features(D.instruments("all_listed"), ["$open", "$close", "$volume"], start_time="2009-01-01")
    frame.columns = ["open", "close", "volume"]
    out = {}
    for symbol, sub in frame.groupby(level="instrument"):
        sub = sub.droplevel("instrument").dropna(subset=["open", "close"])
        if len(sub) > 200:
            out[str(symbol)] = sub
    return out


def member_mask(dates: pd.DatetimeIndex, symbols: list[str]) -> np.ndarray:
    """[date x symbol] True where the symbol is in broad_pit that day."""
    path = Path(QLIB_DIR) / "instruments" / "broad_pit.txt"
    col = {s: j for j, s in enumerate(symbols)}
    mask = np.zeros((len(dates), len(symbols)), dtype=bool)
    for line in path.read_text(encoding="utf-8").splitlines():
        s, a, b = line.split("\t")
        j = col.get(s)
        if j is not None:
            mask[(dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)), j] = True
    return mask


def item_stats(v: pd.Series, rows: np.ndarray, dates: pd.DatetimeIndex, direction: int) -> dict:
    """Event values v (one per event) -> day mean -> quarter mean -> t, plus halves."""
    df = pd.DataFrame({"v": v.to_numpy(), "d": dates[rows]}).dropna()
    if df.empty:
        return {"t": None, "quarters": 0}
    daily = df.groupby("d")["v"].mean()
    q = daily.groupby(daily.index.to_period("Q"))
    means = q.mean()[q.size() >= MIN_EVENT_DAYS]
    n = len(means)
    if n < 3:
        return {"t": None, "quarters": n}
    t = float(means.mean() / (means.std(ddof=1) / np.sqrt(n)))
    first, second = means[means.index < HALF_SPLIT], means[means.index >= HALF_SPLIT]
    return {"mean": float(means.mean()), "t": t, "directional_t": t * direction, "quarters": n,
            "share_in_direction": float(((means * direction) > 0).mean()),
            "first_half_mean": float(first.mean()) if len(first) else None,
            "second_half_mean": float(second.mean()) if len(second) else None,
            "event_days": int(daily.size), "events": int(len(df))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=QLIB_DIR, region=REG_US, logging_level=logging.ERROR)
    # Point the shared SEC helpers at the every-listing cache and ticker list.
    sec_data.SEC_DIR = rp.SEC_DIR = SEC_ALL
    sec_data.BROAD_FILE = Path(QLIB_DIR) / "instruments" / "all_listed.txt"
    prices = load_prices()
    cik_to_sym = one_ticker_per_cik(prices)
    symbols = sorted(set(cik_to_sym.values()))
    close_all = pd.DataFrame({s: prices[s]["close"] for s in prices}).sort_index()
    close = close_all[symbols]
    dates = close.index

    rp.EVENT_START, rp.EVENT_END = EVENT_START, EVENT_END
    ev = rp.place(rp.build_events(cik_to_sym), close)
    members = member_mask(dates, symbols)
    ev = ev[members[ev["row"].to_numpy(), ev["col"].to_numpy()]].reset_index(drop=True)
    print(f"events {len(ev)} ({ev['symbol'].nunique()} stocks, members on the day), beats "
          f"{int(ev['H1_beat'].sum())}, misses {int(ev['H2_miss'].sum())}; announced "
          f"{ev['ann'].min().date()} ~ {ev['ann'].max().date()}")
    print("per quarter:", ev.groupby(ev["ann"].dt.to_period("Q")).size().to_dict())
    if args.smoke:
        return 0
    if OUTPUT.exists():
        print(f"{OUTPUT} exists: the first full run decides.")
        return 1

    def pct_matrix(h: int) -> np.ndarray:
        ret = forward(prices, h, close_all.index)[symbols].to_numpy(float)
        ret = np.where(members, ret, np.nan)
        return (pd.DataFrame(ret).rank(axis=1, pct=True) - 0.5).to_numpy(float)

    P = pct_matrix(rp.PRIMARY)
    v = pd.Series(P[ev["row"].to_numpy(), ev["col"].to_numpy()])
    rows = ev["row"].to_numpy()
    label = np.where(ev["H1_beat"], 1, np.where(ev["H2_miss"], -1, 0))

    out = {"events": int(len(ev)), "stocks": int(ev["symbol"].nunique()), "items": {}}
    for name, d in ITEMS.items():
        code = 1 if name == "H1_beat" else -1
        out["items"][name] = {"stats": item_stats(v[label == code], rows[label == code], dates, d)}

    # Null: shuffle labels within each firm's own announcements.
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(ev["symbol"].to_numpy() == s) for s in ev["symbol"].unique()]
    maxima = []
    for _ in range(DRAWS):
        shuffled = label.copy()
        for g in groups:
            if len(g) > 1:
                shuffled[g] = rng.permutation(label[g])
        ts = []
        for name, d in ITEMS.items():
            code = 1 if name == "H1_beat" else -1
            s = item_stats(v[shuffled == code], rows[shuffled == code], dates, d)
            ts.append(s["directional_t"] if s.get("t") is not None else -np.inf)
        maxima.append(max(ts))
    fin = [x for x in maxima if np.isfinite(x)]
    thr = float(np.quantile(fin, 1 - SIG))
    out["threshold"], out["null_median"] = thr, float(np.median(fin))

    for name, d in ITEMS.items():
        s = out["items"][name]["stats"]
        ok = (s.get("t") is not None and s["directional_t"] >= thr and s["share_in_direction"] >= MIN_SHARE
              and s["first_half_mean"] is not None and s["second_half_mean"] is not None
              and d * s["first_half_mean"] > 0 and d * s["second_half_mean"] > 0)
        out["items"][name]["verdict"] = "effective" if ok else "not effective"
        # Listed only: other horizons.
        for h in rp.LISTED:
            Ph = pct_matrix(h)
            code = 1 if name == "H1_beat" else -1
            vh = pd.Series(Ph[ev["row"].to_numpy(), ev["col"].to_numpy()])
            out["items"][name][f"h{h}"] = item_stats(vh[label == code], rows[label == code], dates, d)

    OUTPUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\nthreshold dir t >= {thr:+.2f} (null median {np.median(fin):+.2f}), h = {rp.PRIMARY}")
    for name, e in out["items"].items():
        s = e["stats"]
        if s.get("t") is None:
            print(f"  {name}: too few quarters ({s.get('quarters')})")
            continue
        print(f"  {name}: events {s['events']}  mean {s['mean']:+.4f}  dir t {s['directional_t']:+.2f}  "
              f"{s['share_in_direction']:.0%} of {s['quarters']} q  halves {s['first_half_mean']:+.4f} / "
              f"{s['second_half_mean']:+.4f}  {e['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
