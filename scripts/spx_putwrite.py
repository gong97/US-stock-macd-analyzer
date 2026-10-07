r"""S&P 500 index: is there a variance risk premium, and did selling index puts earn more than its equity exposure explains?

Why test this / what came before
--------------------------------
2026-10-07: after ml-avoid-h21/h42 showed the ML ranking has nothing to say
about option prices (the bottom list's puts broke even at 0.82-0.91 x RV60,
no different from a random small cap), the user asked about S&P 500 option
data. The ML model has no signal on the S&P 500 (ml-sp500-signal, PIT Rank
IC +0.0005), so any S&P 500 option edge has to come from option pricing
itself, chiefly the variance risk premium: implied volatility above the
volatility that follows. Before paying for option histories (ORATS about
$399, historicaloptiondata.com ALLSPX), this checks on free data whether the
premium exists on the index and whether the simplest way to collect it --
Cboe's PutWrite index -- earned it.

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- The literature, not our numbers: index variance risk premium positive on
  average (Carr & Wu 2009; Bollerslev, Tauchen & Zhou 2009); Cboe-commissioned
  studies of PUT (1986-2015) reporting returns close to the S&P 500 with
  lower volatility, and large losses in 2008. This test is a replication on
  our own data, not a discovery.
- Data coverage only: PUT daily 2007-01-04 ~ 2026-10-06 (a handful of
  scattered points before); VIX daily 1990-01-02 ~; ^SP500TR 1988-01-04 ~;
  ^GSPC 1985 ~; ^IRX 1985 ~. The last VIX close (15.01, 2026-10-06), seen
  in the file tail. No return, premium or drawdown has been computed.

Definitions
-----------
    Month end      last session of each calendar month in the VIX file.
    Realised var   RV2(t) = 252/21 * sum of squared daily log returns of the
                   S&P 500 (^GSPC close) over the 21 sessions after t.
    VRP            (VIX_t / 100)^2 - RV2(t), one value per month end,
                   1990-01 ~ the last month end with 21 sessions after it.
                   VIX^2 is the 30-day variance swap rate, so this is the
                   payoff of being short one month of variance.
    PUT excess     PUT monthly return (month end to month end) minus the
                   1-month T-bill return, proxied by ^IRX / 100 / 12 at the
                   start of the month (^IRX is the 13-week rate: an
                   approximation, stated).
    SPX excess     ^SP500TR monthly return minus the same T-bill return.
    Alpha          intercept of PUT excess on SPX excess, monthly, OLS.
    t              Newey-West (Bartlett) lag 3 for both: monthly VRP and
                   PUT returns are autocorrelated through volatility
                   clustering. Halves: first and second half of the months.

Pre-registered criteria (written 2026-10-07, before any return or premium was computed)
---------------------------------------------------------------------------------------
Family of 2, Holm on t, one-sided a = 0.025: the larger needs 2.24, the other
1.96, stop at the first failure.
  spx-vrp:       mean VRP > 0 and t >= its Holm threshold; >= 60% of months
                 positive; both halves positive.
  spx-putwrite:  alpha > 0 and NW t >= its Holm threshold; alpha positive in
                 both halves.

Reported but not used to decide
-------------------------------
- VRP in volatility points (VIX - RV), its median, worst months.
- PUT and SPX: annualised return, volatility, Sharpe, skew, worst month, max
  drawdown and its dates, 2008-09 / 2020-03 / 2022 drawdowns, beta.
- BXM (covered calls, 2007 ~) the same way.
- VRP by VIX tercile at the month end (whether the premium depends on the
  level: a timing question, not tested here).

Decided in advance
------------------
- Both pass -> the index premium and its PutWrite harvest are confirmed on
  our data. Next step offered to the user, not taken: buy option histories
  (ORATS) and register a single-name / strike / tenor test. Nothing changes
  in the daily report.
- spx-vrp passes, spx-putwrite fails -> the premium exists but a monthly
  at-the-money put-write does not keep it beyond its equity exposure; any
  further work is about strike and tenor and needs option prices.
- spx-vrp fails -> stop; do not buy option data for this purpose.

Usage
-----
    .\.venv\Scripts\python.exe scripts\spx_putwrite.py --fetch   # Cboe CSVs + yfinance
    .\.venv\Scripts\python.exe scripts\spx_putwrite.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RAW = Path.home() / ".qlib" / "research" / "spx_vrp_raw"
OUT = REPO / "docs" / "spx_putwrite.json"
CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
YF = ("^SP500TR", "^GSPC", "^IRX")
RV_DAYS = 21
NW_LAG = 3
HOLM = (2.2414, 1.96)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("spx_putwrite")


def fetch() -> None:
    import urllib.request

    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    for s in ("PUT", "VIX", "BXM"):
        req = urllib.request.Request(CBOE.format(s), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            (RAW / f"{s}_History.csv").write_bytes(r.read())
    for t in YF:
        h = yf.download(t, start="1985-01-01", auto_adjust=False, progress=False)
        h.columns = [c[0] if isinstance(c, tuple) else c for c in h.columns]
        h.to_csv(RAW / f"{t.strip('^')}.csv")
    logger.info("fetched into %s", RAW)


def cboe(name: str, col: str) -> pd.Series:
    df = pd.read_csv(RAW / f"{name}_History.csv")
    s = pd.Series(df[col].values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"), name=name)
    return s.sort_index()


def yfc(name: str) -> pd.Series:
    df = pd.read_csv(RAW / f"{name}.csv", index_col=0, parse_dates=True)
    return df["Close"].dropna().sort_index()


def nw_mean_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    """t of the mean with a Newey-West (Bartlett) variance (as scripts/replicate_insider.py)."""
    x = x[np.isfinite(x)]
    n = len(x)
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / math.sqrt(s / n))


def nw_ols(y: np.ndarray, x: np.ndarray, lag: int = NW_LAG) -> tuple[float, float, float]:
    """Intercept, its Newey-West t, and slope of y on x."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    n = len(y)
    u = X * e[:, None]
    S = u.T @ u / n
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k] / n
        S += (1 - k / (lag + 1)) * (g + g.T)
    inv = np.linalg.inv(X.T @ X / n)
    cov = inv @ S @ inv / n
    return float(beta[0]), float(beta[0] / math.sqrt(cov[0, 0])), float(beta[1])


def perf(r: pd.Series, rf: pd.Series) -> dict:
    """Monthly simple returns -> summary."""
    ex = r - rf.reindex(r.index)
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    trough = dd.idxmin()
    peak = wealth.loc[:trough].idxmax()

    def window_dd(a: str, b: str) -> float:
        w = wealth.loc[a:b]
        return round(float((w / w.cummax() - 1).min()), 4) if len(w) else float("nan")

    return {
        "months": int(len(r)),
        "ann_return": round(float(wealth.iloc[-1] ** (12 / len(r)) - 1), 4),
        "ann_vol": round(float(r.std() * math.sqrt(12)), 4),
        "sharpe": round(float(ex.mean() / ex.std() * math.sqrt(12)), 2),
        "skew": round(float(r.skew()), 2),
        "worst_month": [str(r.idxmin().date()), round(float(r.min()), 4)],
        "max_drawdown": round(float(dd.min()), 4),
        "max_drawdown_peak_trough": [str(peak.date()), str(trough.date())],
        "dd_2008_09": window_dd("2007-10-31", "2009-12-31"),
        "dd_2020": window_dd("2020-01-31", "2020-12-31"),
        "dd_2022": window_dd("2021-12-31", "2022-12-31"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch()
        return 0

    vix = cboe("VIX", "CLOSE")
    put = cboe("PUT", "PUT")
    bxm = cboe("BXM", "BXM")
    spx = yfc("GSPC")
    sptr = yfc("SP500TR")
    irx = yfc("IRX")

    # ---- VRP
    logret = np.log(spx).diff()
    month_ends = vix.groupby(vix.index.to_period("M")).apply(lambda s: s.index.max())
    pos = {d: i for i, d in enumerate(spx.index)}
    rows = []
    for d in month_ends:
        if d not in pos:
            continue
        i = pos[d]
        if i + RV_DAYS >= len(spx):
            continue
        rv2 = 252 / RV_DAYS * float((logret.iloc[i + 1:i + RV_DAYS + 1] ** 2).sum())
        v = float(vix.loc[d]) / 100
        rows.append({"date": d, "vix": v, "rv": math.sqrt(rv2), "vrp": v * v - rv2})
    vrp = pd.DataFrame(rows).set_index("date")
    x = vrp["vrp"].values
    half = len(x) // 2
    terc = pd.qcut(vrp["vix"], 3, labels=["low", "mid", "high"])
    res_vrp = {
        "months": int(len(x)), "first": str(vrp.index[0].date()), "last": str(vrp.index[-1].date()),
        "mean_var": round(float(x.mean()), 5), "nw_t": round(nw_mean_t(x), 2),
        "months_positive": round(float((x > 0).mean()), 3),
        "halves": [round(float(x[:half].mean()), 5), round(float(x[half:].mean()), 5)],
        "vol_points_mean": round(float((vrp.vix - vrp.rv).mean() * 100), 2),
        "vol_points_median": round(float((vrp.vix - vrp.rv).median() * 100), 2),
        "worst_months": [[str(d.date()), round(float(v), 4)] for d, v in vrp["vrp"].nsmallest(5).items()],
        "by_vix_tercile": {str(k): {"mean_var": round(float(g.mean()), 5), "positive": round(float((g > 0).mean()), 3),
                                    "n": int(len(g))}
                           for k, g in vrp["vrp"].groupby(terc, observed=True)},
    }
    logger.info("VRP: %s", res_vrp)

    # ---- PutWrite
    def monthly(s: pd.Series) -> pd.Series:
        m = s.groupby(s.index.to_period("M")).last()
        return m.pct_change().dropna()

    start = "2007-01"
    put_m = monthly(put[put.index >= "2007-01-01"])
    put_m = put_m[put_m.index > pd.Period(start, "M")]
    # Month end to month end: drop the current, incomplete month.
    if put.index[-1] < (put.index[-1] + pd.offsets.BMonthEnd(0)):
        put_m = put_m[put_m.index < put.index[-1].to_period("M")]
    spx_m = monthly(sptr).reindex(put_m.index)
    bxm_m = monthly(bxm).reindex(put_m.index).dropna()
    # T-bill return over month m: ^IRX at the end of month m-1.
    irx_m = irx.groupby(irx.index.to_period("M")).last().shift(1) / 100 / 12
    rf = irx_m.reindex(put_m.index)
    keep = spx_m.notna() & rf.notna()
    put_m, spx_m, rf = put_m[keep], spx_m[keep], rf[keep]
    y = (put_m - rf).values
    xx = (spx_m - rf).values
    alpha, t_alpha, beta = nw_ols(y, xx)
    h = len(y) // 2
    a1 = nw_ols(y[:h], xx[:h])[0]
    a2 = nw_ols(y[h:], xx[h:])[0]
    res_put = {
        "months": int(len(y)), "first": str(put_m.index[0]), "last": str(put_m.index[-1]),
        "alpha_monthly": round(alpha, 5), "alpha_annual": round(alpha * 12, 4), "nw_t": round(t_alpha, 2),
        "beta": round(beta, 3), "halves_alpha_monthly": [round(a1, 5), round(a2, 5)],
        "put": perf(put_m.to_timestamp("M"), rf.to_timestamp("M")),
        "spx_tr": perf(spx_m.to_timestamp("M"), rf.to_timestamp("M")),
    }
    if len(bxm_m):
        yb = (bxm_m - rf.reindex(bxm_m.index)).dropna()
        ab, tb, bb = nw_ols(yb.values, (spx_m - rf).reindex(yb.index).values)
        res_put["bxm"] = {"alpha_annual": round(ab * 12, 4), "nw_t": round(tb, 2), "beta": round(bb, 3),
                          **perf(bxm_m.to_timestamp("M"), rf.to_timestamp("M"))}
    logger.info("PUT: %s", res_put)

    # ---- verdicts (Holm on t)
    items = {"spx-vrp": res_vrp["nw_t"], "spx-putwrite": res_put["nw_t"]}
    order = sorted(items, key=items.get, reverse=True)
    stopped = False
    verdict = {}
    for k, name in enumerate(order):
        thr = HOLM[k]
        t_ok = not stopped and items[name] >= thr
        stopped = stopped or not t_ok
        if name == "spx-vrp":
            ok = t_ok and res_vrp["mean_var"] > 0 and res_vrp["months_positive"] >= 0.60 and min(res_vrp["halves"]) > 0
        else:
            ok = t_ok and alpha > 0 and min(a1, a2) > 0
        verdict[name] = {"t": items[name], "threshold": thr, "pass": bool(ok)}
    logger.info("verdict: %s", verdict)

    OUT.write_text(json.dumps({"vrp": res_vrp, "putwrite": res_put, "verdict": verdict}, indent=2) + "\n",
                   encoding="utf-8")
    logger.info("wrote %s", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
