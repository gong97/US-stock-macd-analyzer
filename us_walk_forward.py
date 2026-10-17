r"""Walk-forward evaluation: does the model hold up, and for how long?

Usage:
    .\.venv\Scripts\python.exe us_walk_forward.py

    .\.venv\Scripts\python.exe us_walk_forward.py `
        --first-train-end 2022-12-31 `
        --last-test-end 2026-08-01 `
        --step-months 3 `
        --output walkforward.metrics.json

The question this answers
-------------------------
us_train_qlib_model.py trains once and tests once. A single Rank IC from a
single window cannot distinguish a real signal from a lucky quarter -- the
first US run produced +0.033 on validation and -0.015 on test, which is
exactly the ambiguity that needs more than one window to resolve.

This cuts the timeline into successive windows, trains an independent model in
each, evaluates only on data after that window's training end, and lays the
Rank ICs out as a series. Two readings, two decisions:

1. Across windows -- does test IC trend down over calendar time?
   A downtrend means the market itself is changing and the
   feature-to-return relationship is drifting.

2. Within a window -- first half versus second half of the test segment.
   A materially worse second half bounds how long a trained model stays
   useful, which is the retraining interval.

Relationship to us_train_qlib_model.py
--------------------------------------
Features, label, universe, LGB parameters and the IC computation are all
imported rather than reimplemented. Change either side and the two stay
consistent; copy the logic instead and the A/B conclusion eventually breaks
because the halves drifted apart.

This script writes no pred.pkl and no model file. It is evaluation only and
does not touch the daily pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from us_qlib_handler import MAX_ABS_LABEL
from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity

# Reuse the training script's already-settled pieces rather than restating them.
from us_train_qlib_model import (
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_TRAIN_START,
    LABEL_HORIZON,
    QLIB_DATA_DIR,
    check_data_dir,
    evaluate_segment,
    load_market_symbols,
    set_seeds,
)

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("us_walk_forward")

DEFAULT_STEP_MONTHS = 3
DEFAULT_FIRST_TRAIN_END = "2021-12-31"


def add_months(date: datetime, months: int) -> datetime:
    """Add N calendar months, keeping month-end alignment.

    Hand-rolled rather than pulling in dateutil, which the training
    environment may not have.

    Month-end alignment matters: without it, stepping quarterly from 12-31
    hits November's 30 days and every subsequent boundary is off by one, so
    the windows stop lining up with quarters and the results are awkward to
    reconcile afterwards.
    """
    year = date.year + (date.month - 1 + months) // 12
    month = (date.month - 1 + months) % 12 + 1

    if month == 12:
        next_month_first = datetime(year + 1, 1, 1)
    else:
        next_month_first = datetime(year, month + 1, 1)

    last_day = (next_month_first - timedelta(days=1)).day

    # Was the input itself a month end?
    if date.month == 12:
        input_month_last = 31
    else:
        input_month_last = (
            datetime(date.year, date.month + 1, 1) - timedelta(days=1)
        ).day

    is_month_end = date.day == input_month_last
    day = last_day if is_month_end else min(date.day, last_day)

    return date.replace(year=year, month=month, day=day)


def build_windows(
    first_train_end: str,
    last_test_end: str,
    step_months: int = DEFAULT_STEP_MONTHS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    train_start: str = DEFAULT_TRAIN_START,
) -> list[dict]:
    """Cut a series of expanding windows.

    Each window:
        train:  train_start           .. train_end
        (embargo_days gap, covering the label's forward horizon)
        test:   train_end + embargo   .. the next train_end

    Expanding, not rolling: train_start is fixed and train_end advances, so
    the training set grows. That mirrors live practice -- you use whatever
    history exists rather than discarding the oldest.

    Test segments abut one another, so together they tile the evaluation
    period without overlap.
    """
    windows: list[dict] = []

    cursor = datetime.strptime(first_train_end, "%Y-%m-%d")
    final = datetime.strptime(last_test_end, "%Y-%m-%d")

    while True:
        test_start = cursor + timedelta(days=int(embargo_days))
        next_train_end = add_months(cursor, int(step_months))
        test_end = min(next_train_end, final)

        if test_start > test_end:
            break

        # Drop a trailing stub shorter than half a step: too few days for the
        # IC to mean anything, and averaging it in drags the trend around.
        span_days = (test_end - test_start).days
        min_span = int(step_months) * 30 // 2
        is_last = next_train_end >= final

        if is_last and span_days < min_span and windows:
            logger.info(
                "dropping the final window: test span %d days is under %d",
                span_days,
                min_span,
            )
            break

        windows.append(
            {
                "index": len(windows) + 1,
                "train": (train_start, cursor.strftime("%Y-%m-%d")),
                "test": (
                    test_start.strftime("%Y-%m-%d"),
                    test_end.strftime("%Y-%m-%d"),
                ),
            }
        )

        if is_last:
            break

        cursor = next_train_end

    return windows


def run_window(
    window: dict,
    qlib_data_dir: str,
    market: str = "sp500",
    label_horizon: int = LABEL_HORIZON,
    restrict_to: set[str] | None = None,
    fixed_trees: int = DEFAULT_FIXED_TREES,
) -> dict | None:
    """Train one window's model and evaluate it on that window's test segment."""
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    from us_qlib_handler import (
        ENABLE_EXTRA_TRANSFORMS,
        MAX_ABS_LABEL,
        Alpha158US,
    )

    # Off by default; see ENABLE_EXTRA_TRANSFORMS in us_qlib_handler.py.
    extra_processors = (
        [{"class": "IndustryRelative", "module_path": "us_qlib_handler"}]
        if ENABLE_EXTRA_TRANSFORMS
        else []
    )

    train_start, train_end = window["train"]
    test_start, test_end = window["test"]

    logger.info(
        "window %d  train %s..%s  test %s..%s",
        window["index"], train_start, train_end, test_start, test_end,
    )

    try:
        handler = Alpha158US(
            start_time=train_start,
            end_time=test_end,
            fit_start_time=train_start,
            fit_end_time=train_end,
            instruments=market,
            label_horizon=label_horizon,
            label_mode="return",
            infer_processors=extra_processors,
            learn_processors=[
                # A feature transform, so it runs on both paths when enabled.
                *extra_processors,
                # Before DropnaLabel: masks corrupt labels so DropnaLabel
                # removes them. See MaskExtremeLabel for why this exists.
                {
                    "class": "MaskExtremeLabel",
                    "module_path": "us_qlib_handler",
                    "kwargs": {"max_abs": MAX_ABS_LABEL},
                },
                {"class": "DropnaLabel"},
                {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
            ],
        )

        # No validation segment here: each window trains on a fixed
        # configuration and is judged purely out of sample. Tuning per window
        # would make the windows incomparable, which defeats the purpose.
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (train_start, train_end),
                "test": (test_start, test_end),
            },
        )

        # Same capacity as production, so the walk-forward measures the model
        # the report would actually use. See fit_fixed_capacity.
        model = LGBModel(**LGB_PARAMS)
        fit_fixed_capacity(model, dataset, fixed_trees)

    except Exception as exc:
        logger.warning("window %d failed: %s", window["index"], exc)
        return None

    metrics = evaluate_segment(model, dataset, "test", restrict_to=restrict_to)
    if metrics is None:
        return None

    result = {
        "index": window["index"],
        "train": list(window["train"]),
        "test": list(window["test"]),
        "num_trees": int(model.model.num_trees()),
        **{k: v for k, v in metrics.items() if k != "segment"},
    }

    # Score the full training universe alongside the restricted one. The model
    # is already fitted, so this is a second scoring pass rather than a second
    # run -- it costs seconds against the ~45 minutes the fit took, and it
    # shows per window how much is lost by narrowing the universe rather than
    # only in aggregate.
    if restrict_to is not None:
        full = evaluate_segment(model, dataset, "test")
        if full:
            result["full_universe"] = {
                "rank_ic": full["rank_ic"],
                "rank_icir": full["rank_icir"],
                "rows": full["rows"],
            }

    decay = evaluate_halves(model, dataset, test_start, test_end, restrict_to=restrict_to)
    if decay:
        result["decay"] = decay

    return result


def evaluate_halves(
    model, dataset, test_start: str, test_end: str,
    restrict_to: set[str] | None = None,
) -> dict | None:
    """Split the test segment at its calendar midpoint and score each half.

    This is the most direct evidence of shelf life: same model, same features,
    the only thing that changes is distance from the training cutoff.
    """
    from qlib.contrib.eva.alpha import calc_ic
    from qlib.data.dataset.handler import DataHandlerLP

    try:
        prediction = model.predict(dataset, segment="test")
        label_frame = dataset.prepare(
            "test", col_set="label", data_key=DataHandlerLP.DK_I
        )
    except Exception as exc:
        logger.warning("half-split evaluation failed: %s", exc)
        return None

    if isinstance(prediction, pd.DataFrame):
        prediction = prediction.iloc[:, 0]
    if isinstance(label_frame, pd.DataFrame):
        if label_frame.shape[1] == 0:
            return None
        label = label_frame.iloc[:, 0]
    else:
        label = label_frame

    joined = pd.DataFrame({"pred": prediction, "label": label}).dropna()

    # Same restriction as the headline metric, or the two halves would
    # describe a different universe than the window they belong to.
    if restrict_to is not None:
        instruments = joined.index.get_level_values("instrument")
        joined = joined[instruments.isin(restrict_to)]

    # Corrupt labels reach here through DK_I exactly as they do in
    # evaluate_segment; see the note there.
    joined = joined[joined["label"].abs() <= MAX_ABS_LABEL]

    if joined.empty:
        return None

    start = datetime.strptime(test_start, "%Y-%m-%d")
    end = datetime.strptime(test_end, "%Y-%m-%d")
    midpoint = start + (end - start) / 2

    dates = joined.index.get_level_values("datetime")
    first, second = joined[dates < midpoint], joined[dates >= midpoint]

    def rank_ic(frame: pd.DataFrame) -> float | None:
        if frame.empty:
            return None
        _, series = calc_ic(frame["pred"], frame["label"], dropna=True)
        return float(series.mean()) if not series.empty else None

    first_ic, second_ic = rank_ic(first), rank_ic(second)

    result = {
        "midpoint": midpoint.strftime("%Y-%m-%d"),
        "first_half_rank_ic": first_ic,
        "second_half_rank_ic": second_ic,
    }

    if first_ic is not None and second_ic is not None:
        # Retention answers "how much of the signal survived", so it only means
        # anything when there was a signal to survive and it kept its sign.
        #
        #   first half negative  -> nothing to retain; two negatives divide to
        #                           a flattering positive ratio
        #   sign flip            -> the ratio is negative, which reads as decay
        #                           but actually describes a reversal
        #   first half near zero -> the ratio explodes on noise
        #
        # Observed live: a window with halves +0.0194 and -0.0191 produced
        # -98%, which is arithmetically right and analytically meaningless.
        meaningful = first_ic > 0.005 and second_ic > 0
        result["retention"] = float(second_ic / first_ic) if meaningful else None
        logger.info(
            "    shelf life: first half Rank IC=%+.4f  second=%+.4f  retention=%s",
            first_ic,
            second_ic,
            f"{result['retention']:.0%}" if result["retention"] is not None else "n/a",
        )

    return result


def summarize(results: list[dict]) -> dict:
    """Condense the per-window metrics into something readable in one pass."""
    rank_ics = [r["rank_ic"] for r in results if r.get("rank_ic") is not None]
    retentions = [
        r["decay"]["retention"]
        for r in results
        if r.get("decay") and r["decay"].get("retention") is not None
    ]

    summary: dict = {
        "windows": len(results),
        "mean_rank_ic": float(np.mean(rank_ics)) if rank_ics else None,
        "std_rank_ic": float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else None,
        "worst_window_rank_ic": min(rank_ics) if rank_ics else None,
        "best_window_rank_ic": max(rank_ics) if rank_ics else None,
        "positive_windows": (
            int(sum(1 for ic in rank_ics if ic > 0)) if rank_ics else 0
        ),
        "mean_second_half_retention": (
            float(np.mean(retentions)) if retentions else None
        ),
    }

    # Aggregate the full-universe scores too, when the run was restricted.
    # Comparing the two answers whether narrowing the universe costs anything,
    # which a single-split comparison cannot establish.
    full_ics = [
        r["full_universe"]["rank_ic"]
        for r in results
        if r.get("full_universe") and r["full_universe"].get("rank_ic") is not None
    ]
    if full_ics:
        summary["full_universe"] = {
            "mean_rank_ic": float(np.mean(full_ics)),
            "positive_windows": int(sum(1 for ic in full_ics if ic > 0)),
            "windows": len(full_ics),
        }
        if len(full_ics) > 1:
            std = float(np.std(full_ics, ddof=1))
            if std > 0:
                summary["full_universe"]["t_statistic"] = (
                    float(np.mean(full_ics)) / (std / np.sqrt(len(full_ics)))
                )
        if summary.get("mean_rank_ic") and summary["full_universe"]["mean_rank_ic"]:
            summary["retained_vs_full"] = (
                summary["mean_rank_ic"] / summary["full_universe"]["mean_rank_ic"]
            )

    # Whether the mean Rank IC is distinguishable from zero at all. With a
    # handful of windows this is the difference between "weak signal" and
    # "no evidence of signal", and the two call for different next steps.
    if len(rank_ics) > 1:
        std = float(np.std(rank_ics, ddof=1))
        if std > 0:
            t_stat = float(np.mean(rank_ics)) / (std / np.sqrt(len(rank_ics)))
            summary["t_statistic"] = t_stat
            summary["significant_at_95"] = bool(abs(t_stat) > 2.0)

    # Least squares of window IC against window index: a negative slope means
    # decay over calendar time. Below three windows the slope is meaningless.
    if len(rank_ics) >= 3:
        x = np.arange(len(rank_ics), dtype=float)
        slope = float(np.polyfit(x, np.asarray(rank_ics, dtype=float), 1)[0])
        summary["rank_ic_trend_slope"] = slope
        summary["rank_ic_trend_note"] = (
            "change in Rank IC per window; negative means decay over calendar time"
        )

    return summary


def print_report(results: list[dict], summary: dict) -> None:
    """Print the per-window table and the verdict."""
    print()
    print("=" * 78)
    print("WALK-FORWARD RESULTS")
    print("=" * 78)
    print(
        f"{'win':>4}  {'test window':<24}{'days':>6}{'RankIC':>10}"
        f"{'RankICIR':>10}{'1st half':>10}{'2nd half':>10}"
        + (f"{'full univ':>11}" if any(r.get("full_universe") for r in results) else "")
    )
    print("-" * 78)

    has_full = any(r.get("full_universe") for r in results)

    for row in results:
        decay = row.get("decay") or {}
        first = decay.get("first_half_rank_ic")
        second = decay.get("second_half_rank_ic")
        full = (row.get("full_universe") or {}).get("rank_ic")
        print(
            f"{row['index']:>4}  "
            f"{row['test'][0]}..{row['test'][1]:<12}"
            f"{row['days']:>6}"
            f"{row['rank_ic']:>+10.4f}"
            f"{row['rank_icir']:>+10.3f}"
            f"{(f'{first:+.4f}' if first is not None else 'n/a'):>10}"
            f"{(f'{second:+.4f}' if second is not None else 'n/a'):>10}"
            + (f"{(f'{full:+.4f}' if full is not None else 'n/a'):>11}" if has_full else "")
        )

    print("-" * 78)
    print()

    mean_ic = summary.get("mean_rank_ic")
    if mean_ic is None:
        print("No window produced a usable Rank IC.")
        return

    print(f"windows              : {summary['windows']}")
    print(f"mean Rank IC         : {mean_ic:+.4f}")
    if summary.get("std_rank_ic") is not None:
        print(f"std across windows   : {summary['std_rank_ic']:.4f}")
    print(
        f"range                : {summary['worst_window_rank_ic']:+.4f}"
        f" .. {summary['best_window_rank_ic']:+.4f}"
    )
    print(f"positive windows     : {summary['positive_windows']}/{summary['windows']}")

    if summary.get("t_statistic") is not None:
        print(
            f"t-statistic          : {summary['t_statistic']:+.2f}"
            f"  ({'significant' if summary['significant_at_95'] else 'NOT significant'} at 95%)"
        )

    if summary.get("rank_ic_trend_slope") is not None:
        slope = summary["rank_ic_trend_slope"]
        print(
            f"trend per window     : {slope:+.5f}"
            f"  ({'decaying' if slope < 0 else 'improving'} over calendar time)"
        )

    full = summary.get("full_universe")
    if full:
        print()
        print("full training universe, same models:")
        print(f"  mean Rank IC       : {full['mean_rank_ic']:+.4f}")
        print(f"  positive windows   : {full['positive_windows']}/{full['windows']}")
        if full.get("t_statistic") is not None:
            print(f"  t-statistic        : {full['t_statistic']:+.2f}")
        if summary.get("retained_vs_full") is not None:
            print(
                f"  retained by subset : {summary['retained_vs_full']:.0%}"
                "  (restricted / full)"
            )
        print()

    if summary.get("mean_second_half_retention") is not None:
        retention = summary["mean_second_half_retention"]
        print(f"2nd-half retention   : {retention:.0%}")

    print()
    print("VERDICT")
    print("-" * 78)

    # State the conclusion in terms of what to do next, not just the numbers.
    if summary.get("significant_at_95") and mean_ic > 0.02:
        print("Signal is present and statistically distinguishable from zero.")
        if summary.get("mean_second_half_retention", 1.0) < 0.5:
            print("Retention is poor, so retrain at least every half window.")
    elif mean_ic > 0.02:
        print("Mean Rank IC looks usable but is not significant across windows.")
        print("More windows are needed before trusting it.")
    elif abs(mean_ic) < 0.01:
        print("Mean Rank IC is essentially zero: no evidence of signal.")
        print("Features, label horizon, or universe would need to change --")
        print("hyperparameter tuning will not rescue a zero.")
    else:
        print("Mean Rank IC is weak or negative. Treat as no usable signal.")

    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward evaluation of the Qlib US model"
    )
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--first-train-end", default=DEFAULT_FIRST_TRAIN_END)
    parser.add_argument(
        "--last-test-end",
        default=datetime.now().strftime("%Y-%m-%d"),
    )
    parser.add_argument("--step-months", type=int, default=DEFAULT_STEP_MONTHS)
    parser.add_argument("--embargo-days", type=int, default=DEFAULT_EMBARGO_DAYS)
    parser.add_argument("--market", default="sp500", help="Training universe")
    parser.add_argument(
        "--eval-market",
        default=None,
        help=(
            "Score on this universe instead of the training one. The model "
            "is fitted once and scored twice, so this is nearly free"
        ),
    )
    parser.add_argument("--label-horizon", type=int, default=LABEL_HORIZON)
    parser.add_argument("--qlib-data-dir", default=QLIB_DATA_DIR)
    parser.add_argument("--output", default="walkforward.metrics.json")
    parser.add_argument(
        "--fixed-trees",
        type=int,
        default=DEFAULT_FIXED_TREES,
        help=(
            "Trees per window, matching production training. Results before "
            "2026-09-28 were produced with the equivalent of 1000"
        ),
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Stop after N windows (each trains a model, so this bounds runtime)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds()

    if not check_data_dir(args.qlib_data_dir, args.market):
        sys.exit(1)

    import qlib
    from qlib.constant import REG_US

    qlib.init(provider_uri=args.qlib_data_dir, region=REG_US)
    logger.info("Qlib initialized (region=us)")

    windows = build_windows(
        first_train_end=args.first_train_end,
        last_test_end=args.last_test_end,
        step_months=args.step_months,
        embargo_days=args.embargo_days,
        train_start=args.train_start,
    )

    if args.max_windows:
        windows = windows[: args.max_windows]

    if not windows:
        logger.error("no windows to evaluate; check the date range")
        sys.exit(1)

    if args.fixed_trees <= 0:
        # No validation segment here, so there is nothing to early-stop on.
        logger.error("--fixed-trees must be positive in walk-forward")
        sys.exit(1)

    logger.info(
        "%d window(s), %d-month steps, %d-day embargo",
        len(windows), args.step_months, args.embargo_days,
    )

    restrict_to = None
    if args.eval_market and args.eval_market != args.market:
        restrict_to = load_market_symbols(args.qlib_data_dir, args.eval_market)
        if restrict_to is None:
            logger.error(
                "evaluation market %s has no instruments file", args.eval_market
            )
            sys.exit(1)
        logger.info(
            "evaluating on %s (%d instruments) while training on %s",
            args.eval_market, len(restrict_to), args.market,
        )

    started = datetime.now()
    results: list[dict] = []

    for window in windows:
        result = run_window(
            window,
            qlib_data_dir=args.qlib_data_dir,
            market=args.market,
            label_horizon=args.label_horizon,
            restrict_to=restrict_to,
            fixed_trees=args.fixed_trees,
        )
        if result:
            results.append(result)

    if not results:
        logger.error("every window failed")
        sys.exit(1)

    summary = summarize(results)
    print_report(results, summary)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "train_start": args.train_start,
            "first_train_end": args.first_train_end,
            "last_test_end": args.last_test_end,
            "step_months": args.step_months,
            "embargo_days": args.embargo_days,
            "market": args.market,
            "eval_market": args.eval_market,
            "label_horizon": args.label_horizon,
            "fixed_trees": args.fixed_trees,
            # extra rate-exposure columns (us_qlib_handler.enabled_macro_betas); empty in production
            "macro_betas": os.environ.get("US_QLIB_MACRO_BETAS", ""),
        },
        "summary": summary,
        "windows": results,
    }

    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("written: %s", args.output)
    logger.info("finished in %.0fs", (datetime.now() - started).total_seconds())


if __name__ == "__main__":
    main()
