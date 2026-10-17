r"""Interest-rate exposure as a model feature (A-share replication): does a stock's beta to Treasury yield
changes add to the Qlib model's ranking?

Why test this / what came before
--------------------------------
2026-10-17 the user asked how macro factors such as the Fed's benchmark rate affect the model. Nothing
macro has ever been tested in this repo. A rate *level* cannot help: it is one number per day for every
stock, and the label is cross-sectionally rank-normalised, so a shared constant changes no ordering. Only
a stock's *exposure* to rate changes can. The A-share repo tested exactly that (Macd-Qlib-Analyzer
scripts/macro_beta_eval.py and rate_beta_walkforward.py / macro_family_walkforward.py, 2026-09-17):
betas to the China 10-year, the 10y-2y term spread and the China-US spread were all orthogonal to the
existing features and all failed the walk-forward increment (best: term spread t 2.18 against a family
threshold of 2.24). Their per-window deltas were correlated +0.87 to +0.94 with each other, i.e. they
measured "one more column" (research-workflow 4.2), and that repo's closing note says the next single-
column test should be compared with a placebo column, not with the base model. This design does that.

Why these two series: the fed funds target moves only at meetings, so its daily change is zero on almost
every day and a 60-day beta to it is undefined most of the time. The 2-year Treasury yield moves daily
with the market's expected path of the Fed's rate -- it is the tradable form of "the Fed's benchmark
rate". The 10-year adds the long end (term premium, growth / inflation expectations), where long-duration
growth stocks are said to be most rate sensitive. Registered together as a family of two.

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
- The A-share numbers above.
- FRED DGS2 is reachable without a key; first row 1976-06-01, last 2026-10-15 (4.77%). Nothing else.
- Production walk-forward per window (docs/walkforward_pit_broad_vs_sp500.json, 2026-10-05): broad_pit
  Rank IC +0.0589, t 5.80, 9/9; S&P 500 +0.0005. No beta of any kind to any rate series has been computed.

Definitions
-----------
Rate change   d_t = y_t - y_{t-1} for FRED DGS2 / DGS10 (percent), differenced on FRED's own observations,
              then placed on the qlib calendar with gaps left NaN (bond-market holidays the stock market
              trades; filling them first would invent "no change" days and pull betas towards zero).
Feature       RATE2Y_BETA60 / RATE10Y_BETA60 = Ref( Cov(r, d, 60) / Var(d, 60), 1 ), r = close / prev close - 1.
              Lagged one session: H.15 yields for day t are published the next afternoon, so a beta that
              uses day t would not exist when the after-close prediction is made.
Placebo       PLACEBO_BETA60: the same expression on d2y's non-missing values permuted across dates (fixed
              seed 20261017, NaN positions kept): same distribution and coverage, no timing information.
Storage       pseudo-instruments macro_d2y / macro_d10y / macro_placebo, field $chg, written into the
              point-in-time data (~/.qlib/qlib_data/us_data_pit); never listed in any instruments file.
Walk-forward  the production evaluation: train broad_pit, score broad_pit (primary) and sp500 (reported),
              --train-start 2016-01-01 --first-train-end 2021-12-31 --last-test-end 2026-08-11
              --step-months 6 --embargo-days 30 --fixed-trees 60, 9 windows. One extra column per run:
              three runs (2y, 10y, placebo). Same seed and code otherwise.

Pre-registered criteria (written 2026-10-17, before any beta or walk-forward of this design was run)
----------------------------------------------------------------------------------------------------
Gate (scripts/rate_beta_us.py --ortho, broad_pit, 2016-01-01 ~ 2026-08-11): mean daily Spearman
correlation of each candidate with SEPA_MOM60 / SEPA_MOM120 / SEPA_MOM250 / IDX_BETA60 / IDX_RESIDSTD60
must be below 0.50 in absolute value, and the candidate must be computable on >= 60% of stock-days that
have a return. An item failing the gate is redundant and is not run further (it stays in the family:
Holm m = 2 regardless).

Increment, per item: delta_w = candidate_w - placebo_w, broad_pit test-segment Rank IC, paired by test
period. All must hold:
  1. all 9 windows completed in all three runs;
  2. t = mean(delta) / (std(delta) / sqrt(9)) at or above the Holm threshold (m = 2: the larger t needs
     2.24, the other 1.96; stop at the first failure);
  3. delta_w > 0 in >= 6 of 9 windows.

Reported but not used to decide
-------------------------------
Candidate minus the production base (the 2026-10-05 per-window file); placebo minus base (the size of
"one more column" here); the same deltas on sp500; the two candidates' per-window delta correlation;
feature gain share and rank in each window's model; correlation between RATE2Y_BETA60 and RATE10Y_BETA60.

Decided in advance
------------------
- pass -> the column goes into us_qlib_handler.py behind US_QLIB_MACRO_BETAS, still off; before it can
  ship, the daily path needs a FRED fetch with a staleness guard (missing pseudo-instrument = silent
  all-NaN column) and a retrain. Nothing changes in the report without the user.
- fail -> the switch stays, off; this line closes. Other maturities, the fed funds rate itself, FOMC-day
  dummies and rate *levels* are not retested -- a level is constant across stocks, and other maturities
  are the same idea with new parameters.
- gate fails for both -> closed at the gate, no walk-forward.

Usage
-----
    .venv\Scripts\python scripts\rate_beta_us.py --fetch       # FRED -> cache/macro/fred_dgs.csv
    .venv\Scripts\python scripts\rate_beta_us.py --store       # pseudo-instruments into us_data_pit
    .venv\Scripts\python scripts\rate_beta_us.py --ortho       # gate
    .venv\Scripts\python scripts\rate_beta_us.py --run         # three walk-forwards, hours
    .venv\Scripts\python scripts\rate_beta_us.py --report      # verdict -> docs/rate_beta_us.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

QLIB_DIR = Path.home() / ".qlib" / "qlib_data" / "us_data_pit"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
FRED_CSV = REPO / "cache" / "macro" / "fred_dgs.csv"
REPORT = REPO / "docs" / "rate_beta_us.json"
BASE = REPO / "docs" / "walkforward_pit_broad_vs_sp500.json"
SEED = 20261017

START, END = "2016-01-01", "2026-08-11"
WF_ARGS = [
    "--market", "broad_pit", "--eval-market", "sp500", "--qlib-data-dir", str(QLIB_DIR),
    "--train-start", "2016-01-01", "--first-train-end", "2021-12-31", "--last-test-end", END,
    "--step-months", "6", "--embargo-days", "30", "--fixed-trees", "60",
]
RUNS = {"d2y": "RATE2Y_BETA60", "d10y": "RATE10Y_BETA60", "placebo": "PLACEBO_BETA60"}
CANDIDATES = ("d2y", "d10y")
CONTROLS = ("SEPA_MOM60", "SEPA_MOM120", "SEPA_MOM250", "IDX_BETA60", "IDX_RESIDSTD60")
REDUNDANT = 0.50
MIN_COVERAGE = 0.60
WINDOWS = 9
MIN_BETTER = 6
HOLM = (2.24, 1.96)


def run_output(key: str) -> Path:
    return REPO / "docs" / f"walkforward_ratebeta_{key}.json"


# ---------------------------------------------------------------- data

def fetch() -> None:
    frames = []
    for series in ("DGS2", "DGS10"):
        df = pd.read_csv(FRED_URL.format(series=series), na_values=["."])
        df = df.rename(columns={"observation_date": "date"}).set_index("date")
        frames.append(df[series])
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()  # DGS10 starts 1962, DGS2 1976: the union is not ordered
    FRED_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FRED_CSV)
    print(f"{FRED_CSV}: {len(out)} rows, {out.index[0].date()} ~ {out.index[-1].date()}")


def change_series(raw: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Differenced on FRED's own observations, then placed on the calendar; gaps stay NaN."""
    native = raw.dropna().sort_index()
    return native.diff().reindex(calendar)


def placebo_series(real: pd.Series) -> pd.Series:
    out = real.copy()
    mask = out.notna().to_numpy()
    values = out.to_numpy()[mask]
    rng = np.random.default_rng(SEED)
    out.iloc[np.flatnonzero(mask)] = rng.permutation(values)
    return out


def store() -> None:
    from us_qlib_handler import MACRO_FIELD, MACRO_INSTRUMENTS

    calendar = pd.DatetimeIndex(pd.to_datetime(
        (QLIB_DIR / "calendars" / "day.txt").read_text().split()))
    fred = pd.read_csv(FRED_CSV, index_col=0, parse_dates=True)
    series = {"d2y": change_series(fred["DGS2"], calendar), "d10y": change_series(fred["DGS10"], calendar)}
    series["placebo"] = placebo_series(series["d2y"])
    listed = set()
    for txt in (QLIB_DIR / "instruments").glob("*.txt"):
        listed |= {line.split("\t", 1)[0].strip().lower() for line in txt.read_text().splitlines() if line.strip()}
    for key, s in series.items():
        inst = MACRO_INSTRUMENTS[key]
        if inst in listed:
            raise SystemExit(f"{inst} is listed in an instruments file and would be trained as a stock")
        values = s.to_numpy(dtype="<f4")
        coverage = float(np.isfinite(values[1:]).mean())
        if coverage < 0.95:
            raise SystemExit(f"{key}: only {coverage:.1%} of sessions covered; FRED fetch looks broken")
        target = QLIB_DIR / "features" / inst
        target.mkdir(parents=True, exist_ok=True)
        np.concatenate(([0.0], values)).astype("<f4").tofile(target / f"{MACRO_FIELD}.day.bin")
        print(f"{inst}: {len(values)} sessions {calendar[0].date()} ~ {calendar[-1].date()}, coverage {coverage:.1%}")


# ---------------------------------------------------------------- gate

def ortho() -> dict:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D

    from us_qlib_handler import EXTRA_FEATURES, macro_beta_expression

    qlib.init(provider_uri=str(QLIB_DIR), region=REG_US)
    exprs = dict((name, expr) for expr, name in EXTRA_FEATURES)
    fields = {name: exprs[name] for name in CONTROLS}
    for key in (*CANDIDATES, "placebo"):
        fields[RUNS[key]] = macro_beta_expression(key)
    fields["RET"] = "$close/Ref($close,1)-1"
    inst = D.instruments("broad_pit")
    df = D.features(inst, list(fields.values()), start_time=START, end_time=END)
    df.columns = list(fields.keys())
    # rank within each day on the NAMED datetime level (memory: qlib-rank-ic-groupby-trap)
    has_ret = df["RET"].notna()
    out = {"coverage": {}, "mean_daily_spearman": {}}
    ranks = df.drop(columns="RET").groupby(level="datetime").rank(pct=True)
    for key in (*CANDIDATES, "placebo"):
        name = RUNS[key]
        out["coverage"][name] = float(df.loc[has_ret, name].notna().mean())
        corr = {}
        for other in (*CONTROLS, *(RUNS[k] for k in (*CANDIDATES, "placebo") if k != key)):
            pair = ranks[[name, other]].dropna()
            daily = pair.groupby(level="datetime").apply(
                lambda g: g[name].corr(g[other]) if len(g) >= 30 else np.nan)
            corr[other] = float(daily.mean())
        out["mean_daily_spearman"][name] = corr
    out["gate"] = {
        RUNS[k]: bool(out["coverage"][RUNS[k]] >= MIN_COVERAGE
                      and all(abs(out["mean_daily_spearman"][RUNS[k]][c]) < REDUNDANT for c in CONTROLS))
        for k in CANDIDATES
    }
    print(json.dumps(out, indent=1))
    _merge_report({"ortho": out})
    return out


# ---------------------------------------------------------------- walk-forward

def verify_store() -> list[str]:
    from us_qlib_handler import MACRO_FIELD, MACRO_INSTRUMENTS

    problems = []
    n_cal = len((QLIB_DIR / "calendars" / "day.txt").read_text().split())
    for key, inst in MACRO_INSTRUMENTS.items():
        path = QLIB_DIR / "features" / inst / f"{MACRO_FIELD}.day.bin"
        if not path.is_file():
            problems.append(f"missing {path}: run --store")
            continue
        raw = np.fromfile(path, dtype="<f4")
        if int(raw[0]) != 0 or len(raw) - 1 != n_cal:
            problems.append(f"{inst} does not match the calendar ({len(raw) - 1} vs {n_cal}): run --store")
    return problems


def run() -> None:
    problems = verify_store()
    if problems:
        raise SystemExit("\n".join(problems))
    gate = json.loads(REPORT.read_text())["ortho"]["gate"] if REPORT.is_file() else None
    if gate is None:
        raise SystemExit("run --ortho first")
    keys = [k for k in CANDIDATES if gate[RUNS[k]]]
    if not keys:
        print("both candidates failed the gate: closed, no walk-forward")
        return
    for key in [*keys, "placebo"]:
        out = run_output(key)
        if out.is_file():
            print(f"{out.name} exists, skipped")
            continue
        env = {**os.environ, "US_QLIB_MACRO_BETAS": key}
        cmd = [sys.executable, str(REPO / "us_walk_forward.py"), *WF_ARGS, "--output", str(out)]
        print("running", key, flush=True)
        subprocess.run(cmd, cwd=REPO, env=env, check=True)


def _by_period(payload: dict, field: str) -> dict:
    out = {}
    for w in payload.get("windows", []):
        value = w["full_universe"]["rank_ic"] if field == "broad" else w["rank_ic"]
        out[tuple(w["test"])] = value
    return out


def across(values: list[float]) -> dict:
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1)) if n > 1 else float("nan")
    return {"n": n, "mean": m, "t": m / (sd / math.sqrt(n)) if sd and sd > 0 else float("nan"),
            "positive": sum(x > 0 for x in values), "deltas": values}


def report() -> dict:
    gate = json.loads(REPORT.read_text())["ortho"]["gate"]
    runs = {k: json.loads(run_output(k).read_text()) for k in RUNS if run_output(k).is_file()}
    base = json.loads(BASE.read_text())
    out: dict = {"items": {}, "reported": {}}
    placebo = runs.get("placebo")
    complete = placebo is not None and len(placebo["windows"]) == WINDOWS
    tested = []
    for key in CANDIDATES:
        name = RUNS[key]
        if not gate[name]:
            out["items"][name] = {"verdict": "failed the gate"}
            continue
        cand = runs.get(key)
        if not (complete and cand and len(cand["windows"]) == WINDOWS):
            out["items"][name] = {"verdict": "incomplete: not judged"}
            continue
        c, p = _by_period(cand, "broad"), _by_period(placebo, "broad")
        common = sorted(set(c) & set(p))
        stats = across([c[k] - p[k] for k in common])
        out["items"][name] = stats
        tested.append(name)
        for field in ("broad", "sp500"):
            b = _by_period(base, field)
            cf = _by_period(cand, field)
            pf = _by_period(placebo, field)
            out["reported"][f"{name} minus base ({field})"] = across([cf[k] - b[k] for k in common if k in b])
            out["reported"][f"placebo minus base ({field})"] = across([pf[k] - b[k] for k in common if k in b])
            if field == "sp500":
                out["reported"][f"{name} minus placebo (sp500)"] = across([cf[k] - pf[k] for k in common])
    # Holm over the family of two, larger t first. An item that failed the gate ranks last (no evidence),
    # so a lone tested item takes the first step, 2.24.
    ordered = sorted(tested, key=lambda n: out["items"][n]["t"], reverse=True)
    stop = False
    for i, name in enumerate(ordered):
        item = out["items"][name]
        threshold = HOLM[i]
        passed = (not stop) and item["t"] >= threshold and item["positive"] >= MIN_BETTER
        item.update({"threshold": threshold, "verdict": "pass" if passed else "fail"})
        stop = stop or not passed
    if len(tested) == 2:
        a, b = (out["items"][n]["deltas"] for n in tested)
        out["reported"]["candidate delta correlation"] = float(np.corrcoef(a, b)[0, 1])
    print(json.dumps(out, indent=1))
    _merge_report({"walkforward": out})
    return out


def _merge_report(part: dict) -> None:
    payload = json.loads(REPORT.read_text()) if REPORT.is_file() else {}
    payload.update(part)
    REPORT.write_text(json.dumps(payload, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("fetch", "store", "ortho", "run", "report"):
        ap.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch()
    if args.store:
        store()
    if args.ortho:
        ortho()
    if args.run:
        run()
    if args.report:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
