r"""Where does "excess over the day's median" sit for a random stock-day?

Why this exists
---------------
Returns are right-skewed, so excess over the same day's cross-sectional
median is positive on average for ANY set of stock-days -- no selection
skill required. The A-share repo learned this the expensive way: a signal
at +0.82% (t 2.45) turned out to sit on a zero point of +0.93%.

Any US test that scores events by median-relative excess has to compare
against this number, not against zero. Mean-relative excess has a zero point
of exactly 0 by construction; rank statistics (Rank IC) are unaffected.

Measured 2026-09-28 (data to 2026-09-25, 2016-01 onward, label as the model
uses it, |return| <= 200% as in MaskExtremeLabel):

    universe   stock-days   skew (median day)   zero point (10 sessions)
    sp500       1,307,571        +0.38              +0.13%
    broad       7,123,587        +1.70              +0.31%

Usage:
    .\.venv\Scripts\python.exe scripts\median_zero_point.py
    .\.venv\Scripts\python.exe scripts\median_zero_point.py --markets broad --horizon 20

Written as a file with a __main__ guard on purpose: qlib starts worker
processes that re-import the main module, which fails from stdin on Windows.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

QLIB_DATA_DIR = str(Path.home() / ".qlib" / "qlib_data" / "us_data")


def measure(market: str, horizon: int, start: str, end: str | None) -> dict:
    from qlib.data import D

    # Same label as us_qlib_handler: enter at the next open, exit at the close
    # `horizon` sessions later.
    expression = f"Ref($close,-{horizon})/(Ref($open,-1)+1e-12)-1"
    frame = D.features(D.instruments(market), [expression], start_time=start, end_time=end)
    returns = frame.iloc[:, 0].dropna()
    returns = returns[returns.abs() <= 2.0]

    # Named level: D.features indexes [instrument, datetime].
    by_day = returns.groupby(level="datetime")
    excess_median = returns - by_day.transform("median")
    excess_mean = returns - by_day.transform("mean")
    skew = by_day.skew()

    rng = np.random.default_rng(0)
    n = min(450_000, len(excess_median))
    sample = excess_median.iloc[rng.choice(len(excess_median), size=n, replace=False)]

    return {
        "market": market,
        "stock_days": len(returns),
        "days": int(returns.index.get_level_values("datetime").nunique()),
        "skew_median_day": float(skew.median()),
        "zero_point_median": float(excess_median.mean()),
        "zero_point_median_sample": float(sample.mean()),
        "zero_point_mean": float(excess_mean.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--markets", nargs="+", default=["sp500", "broad"])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--qlib-data-dir", default=QLIB_DATA_DIR)
    args = parser.parse_args()

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=args.qlib_data_dir, region=REG_US, logging_level=logging.ERROR)

    print(f"horizon {args.horizon} sessions, from {args.start}")
    for market in args.markets:
        m = measure(market, args.horizon, args.start, args.end)
        print(
            f"{m['market']:>6}: {m['stock_days']:>10,} stock-days / {m['days']} days | "
            f"skew {m['skew_median_day']:+.2f} | "
            f"zero point vs median {m['zero_point_median']:+.3%} "
            f"(450k sample {m['zero_point_median_sample']:+.3%}) | "
            f"vs mean {m['zero_point_mean']:+.3%}"
        )


if __name__ == "__main__":
    main()
