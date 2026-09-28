r"""Train a LightGBM ranking model on the Qlib US dataset.

Usage:
    .\.venv\Scripts\python.exe us_train_qlib_model.py

    Monthly retrain is just the line above: --train-end defaults to
    today minus the reserved window, so the training horizon advances on its
    own rather than sitting at a hard-coded date.

    .\.venv\Scripts\python.exe us_train_qlib_model.py `
        --train-start 2016-01-01 `
        --pred-days 90 `
        --output pred.pkl

Artifacts:
    pred.pkl            predictions over the test window
    model_us.pkl        the trained model
    train.metrics.json  IC / Rank IC / ICIR per segment, plus the config
                        that produced them

Prerequisites:
    pip install pyqlib lightgbm
    python us_qlib_data.py --steps all      (builds ~/.qlib/qlib_data/us_data)

Ported from the A-share train_qlib_model.py. What carried over: the
train/validation/test split with embargo gaps, CSRankNorm on the label, and
the IC-based evaluation. What did not: the limit-up entry mask, the suspension
gap filter, and the ST-stock exclusion, all of which address A-share market
structure that has no US equivalent.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from us_qlib_handler import MAX_ABS_LABEL
from us_qlib_lgb_params import DEFAULT_FIXED_TREES, LGB_PARAMS, fit_fixed_capacity

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("us_train")

QLIB_DATA_DIR = str(Path.home() / ".qlib" / "qlib_data" / "us_data")

DEFAULT_TRAIN_START = "2016-01-01"
DEFAULT_PRED_DAYS = 90
DEFAULT_VALID_DAYS = 180

# Calendar days held out between adjacent segments.
#
# The label looks 10 sessions forward, so a sample dated t depends on prices
# through roughly t+14 calendar days. Without a gap, the last training samples
# are computed from prices that fall inside the validation window -- the model
# is scored on data it partly saw. 30 days covers the 10-session horizon with
# margin for holidays.
DEFAULT_EMBARGO_DAYS = 30

LABEL_HORIZON = 10
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    """Pin every RNG that affects the result, so a rerun reproduces."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def default_train_end(
    pred_days: int = DEFAULT_PRED_DAYS,
    valid_days: int | None = DEFAULT_VALID_DAYS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> str:
    """Training end date, counted back from today.

    Hard-coding this is the failure it exists to prevent: the training end
    stays put while the calendar advances, so each retrain silently accumulates
    more drift between the model and the market it is predicting.

    Everything after the training window has to be reserved: the test segment,
    the validation segment, and an embargo on either side of validation.
    Without that, train_end lands on pred_start, validation collapses to an
    empty range, and the first sessions of the test window carry labels
    computed from prices inside the training window.
    """
    reserved = int(pred_days) + int(embargo_days)
    if valid_days:
        reserved += int(valid_days) + int(embargo_days)

    return (datetime.now() - timedelta(days=reserved)).strftime("%Y-%m-%d")


def derive_valid_period(
    train_end: str,
    pred_start: str,
    valid_days: int = DEFAULT_VALID_DAYS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> tuple[str, str]:
    """Derive the validation window from train_end rather than fixing it.

    The returned range satisfies three constraints:
      1. starts embargo_days after train_end, avoiding forward-label overlap
      2. ends before pred_start, so tuning never sees the test segment
      3. may come back empty (start after end); the caller decides what to do
    """
    start = datetime.strptime(train_end, "%Y-%m-%d") + timedelta(days=int(embargo_days))
    end = start + timedelta(days=int(valid_days))

    test_floor = datetime.strptime(pred_start, "%Y-%m-%d") - timedelta(days=1)
    end = min(end, test_floor)

    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def check_data_dir(qlib_data_dir: str, market: str = "sp500") -> bool:
    """Verify the Qlib store exists and holds the requested market.

    The market file is checked by name rather than assuming sp500: building a
    different universe writes instruments/<market>.txt, and Qlib's own error
    for a missing market is an empty instrument list rather than a failure, so
    training would proceed on nothing.
    """
    path = Path(qlib_data_dir)

    if not path.is_dir():
        logger.error("Qlib data directory not found: %s", path)
        logger.error("Build it first: python us_qlib_data.py --steps all")
        return False

    for required in ("features", "instruments", "calendars"):
        if not (path / required).is_dir():
            logger.error("%s is missing %s/; rebuild the dataset", path, required)
            return False

    instruments = path / "instruments" / f"{market}.txt"
    if not instruments.is_file():
        available = sorted(
            p.stem for p in (path / "instruments").glob("*.txt")
        )
        logger.error("missing %s", instruments)
        logger.error(
            "available markets: %s",
            ", ".join(available) if available else "none",
        )
        return False

    count = sum(
        1 for line in instruments.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    logger.info("Qlib data OK: %s (market=%s, %d instruments)", path, market, count)
    return True


def load_market_symbols(qlib_data_dir: str, market: str) -> set[str] | None:
    """Read the symbol set for *market* from its instruments file.

    Returns None when the market has no file, which the caller treats as
    "no restriction" rather than "empty universe" -- silently scoring zero
    names would look like a failed segment rather than a configuration error.
    """
    path = Path(qlib_data_dir) / "instruments" / f"{market}.txt"
    if not path.is_file():
        return None

    return {
        line.split("\t")[0]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def find_dead_feature_columns(features: pd.DataFrame) -> dict[str, list[str]]:
    """Feature columns with no value at all, over the segment and on its last day.

    The failure this catches is silent everywhere else. ChangeInstrument
    against a symbol missing from the store yields NaN instead of raising, and
    LightGBM accepts NaN as a routable value, so training, prediction and the
    column-count check all pass. The A-share repo ran for weeks with its two
    benchmark features permanently NaN -- one of them the model's top feature
    -- and it only showed as a bearish skew in the daily scores.

    Two checks, because the failures differ in shape. A benchmark missing
    outright kills the column across the segment. A benchmark whose data stops
    early (a refresh that skipped SPY) kills only the tail, and the last day is
    the one the daily report reads.

    Columns are checked individually rather than as a NaN fraction: sparse
    columns are normal (long lookback windows on recent listings), but a
    column with no value for any name is never legitimate.
    """
    if features is None or features.empty:
        return {"segment": [], "latest_date": []}

    dead_segment = [str(c) for c in features.columns[features.isna().all(axis=0)]]

    # Named level: prepared frames are [datetime, instrument], but D.features
    # is the reverse, and a positional level has already produced a wrong
    # conclusion once in the A-share repo.
    dates = features.index.get_level_values("datetime")
    latest = features[dates == dates.max()]
    dead_latest = [
        str(c)
        for c in latest.columns[latest.isna().all(axis=0)]
        if str(c) not in dead_segment
    ]
    return {"segment": dead_segment, "latest_date": dead_latest}


def check_feature_coverage(dataset, segment: str = "test") -> bool:
    """Log and reject a segment whose feature matrix has a dead column."""
    from qlib.data.dataset.handler import DataHandlerLP

    try:
        features = dataset.prepare(
            segment, col_set="feature", data_key=DataHandlerLP.DK_I
        )
    except Exception as exc:
        logger.error("segment %s: could not read features (%s)", segment, exc)
        return False

    dead = find_dead_feature_columns(features)
    if dead["segment"]:
        logger.error(
            "segment %s: %d feature column(s) entirely NaN: %s -- if these "
            "reference the benchmark, it is missing from the Qlib store",
            segment, len(dead["segment"]), ", ".join(dead["segment"]),
        )
    if dead["latest_date"]:
        logger.error(
            "segment %s: %d feature column(s) entirely NaN on the last day: %s "
            "-- a referenced series stops before the rest of the data",
            segment, len(dead["latest_date"]), ", ".join(dead["latest_date"]),
        )
    if dead["segment"] or dead["latest_date"]:
        return False

    logger.info(
        "segment %s: all %d feature columns populated", segment, features.shape[1]
    )
    return True


def evaluate_segment(
    model, dataset, segment: str, restrict_to: set[str] | None = None
) -> dict | None:
    """Score one segment and return its IC statistics.

    ``restrict_to`` narrows scoring to a subset of instruments without
    retraining or rebuilding the dataset. That separates two questions a
    single universe conflates: what the model can learn from (the training
    cross-section) and where it is expected to work (the traded universe).
    A model trained on 3,000 names may or may not transfer to the 500 that
    are actually held.

    Rank IC is the metric that matters: the model exists to rank names, and
    CSRankNorm turns the training label into a per-day rank, so the raw
    prediction is a rank score rather than a return. The label is pulled with
    DK_I -- the untransformed forward return -- so plain IC stays
    interpretable alongside it.

    Returns None when a segment has no usable rows, which is normal at the
    tail of the test window where the forward label does not exist yet.
    """
    from qlib.contrib.eva.alpha import calc_ic
    from qlib.data.dataset.handler import DataHandlerLP

    try:
        prediction = model.predict(dataset, segment=segment)
        label_frame = dataset.prepare(
            segment, col_set="label", data_key=DataHandlerLP.DK_I
        )
    except Exception as exc:
        logger.warning("segment %s: could not score (%s)", segment, exc)
        return None

    if isinstance(prediction, pd.DataFrame):
        prediction = prediction.iloc[:, 0]

    if isinstance(label_frame, pd.DataFrame):
        if label_frame.shape[1] == 0:
            logger.warning("segment %s has no label column", segment)
            return None
        label = label_frame.iloc[:, 0]
    else:
        label = label_frame

    joined = pd.DataFrame({"pred": prediction, "label": label}).dropna()

    if joined.empty:
        logger.warning("segment %s: no evaluable rows (label all NaN)", segment)
        return None

    if restrict_to is not None:
        before = len(joined)
        instruments = joined.index.get_level_values("instrument")
        joined = joined[instruments.isin(restrict_to)]

        if joined.empty:
            logger.error(
                "segment %s: no rows left after restricting to the evaluation "
                "universe -- the two universes probably do not overlap",
                segment,
            )
            return None

        logger.info(
            "segment %s: scoring %d of %d rows (%d instruments in scope)",
            segment,
            len(joined),
            before,
            joined.index.get_level_values("instrument").nunique(),
        )

    # MaskExtremeLabel runs in learn_processors, which does not touch the DK_I
    # (inference) labels read above, so corrupt rows arrive here intact. Rank
    # IC is immune -- a 1e12 outlier holds the same rank slot as a +50% one --
    # but any metric that averages raw returns is not. One window reported a
    # decile spread of -241,045,990,400%, which is arithmetically correct and
    # tells you nothing.
    #
    # Dropped rather than clipped: a clipped value is still a fabricated
    # return being averaged into a statistic that claims to describe reality.
    extreme = joined["label"].abs() > MAX_ABS_LABEL
    dropped = int(extreme.sum())
    if dropped:
        logger.warning(
            "segment %s: dropped %d label(s) beyond +/-%.0f%% before scoring "
            "(data errors, typically retroactive split adjustment)",
            segment, dropped, MAX_ABS_LABEL * 100,
        )
        joined = joined[~extreme]

        if joined.empty:
            logger.warning("segment %s: nothing left after removing outliers", segment)
            return None

    ic_series, rank_ic_series = calc_ic(joined["pred"], joined["label"], dropna=True)

    if ic_series.empty:
        logger.warning("segment %s: too few names per day to compute IC", segment)
        return None

    def decile_spread(day: pd.DataFrame) -> float:
        # Below 20 names a decile is one or two stocks, and the spread is noise.
        if len(day) < 20:
            return float("nan")
        rank = day["pred"].rank(pct=True)
        return day.loc[rank > 0.9, "label"].mean() - day.loc[rank < 0.1, "label"].mean()

    spread_series = (
        joined.groupby(level="datetime", group_keys=False).apply(decile_spread).dropna()
    )

    def ratio(series: pd.Series) -> float:
        std = series.std()
        if not np.isfinite(std) or std == 0:
            return float("nan")
        return float(series.mean() / std)

    metrics = {
        "segment": segment,
        "rows": int(len(joined)),
        "days": int(len(ic_series)),
        "ic": float(ic_series.mean()),
        "ic_std": float(ic_series.std()),
        "icir": ratio(ic_series),
        "rank_ic": float(rank_ic_series.mean()),
        "rank_ic_std": float(rank_ic_series.std()),
        "rank_icir": ratio(rank_ic_series),
        "positive_ic_days": float((ic_series > 0).mean()),
        "top_bottom_decile_spread": (
            float(spread_series.mean()) if len(spread_series) else float("nan")
        ),
    }

    logger.info(
        "%-6s  rows %7d  days %4d  IC=%+.4f  RankIC=%+.4f  RankICIR=%+.3f  "
        "IC>0 %.0f%%  decile spread %+.2f%%",
        segment,
        metrics["rows"],
        metrics["days"],
        metrics["ic"],
        metrics["rank_ic"],
        metrics["rank_icir"],
        metrics["positive_ic_days"] * 100,
        metrics["top_bottom_decile_spread"] * 100,
    )

    return metrics


def train(
    train_start: str,
    train_end: str,
    pred_start: str,
    pred_end: str,
    output_path: Path,
    qlib_data_dir: str = QLIB_DATA_DIR,
    valid_start: str | None = None,
    valid_end: str | None = None,
    market: str = "sp500",
    eval_market: str | None = None,
    label_horizon: int = LABEL_HORIZON,
    model_path: Path | None = None,
    metrics_path: Path | None = None,
    fixed_trees: int = DEFAULT_FIXED_TREES,
) -> bool:
    """Full training run: init, build dataset, fit, evaluate, predict, save."""
    import qlib
    from qlib.constant import REG_US

    try:
        qlib.init(provider_uri=qlib_data_dir, region=REG_US)
        logger.info("Qlib initialized (region=us)")
    except Exception as exc:
        logger.exception("Qlib init failed: %s", exc)
        return False

    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    from us_qlib_handler import Alpha158US, BENCHMARK, FEATURE_SET_VERSION

    if valid_start is None or valid_end is None:
        valid_start, valid_end = derive_valid_period(
            train_end=train_end, pred_start=pred_start
        )

    if valid_start >= valid_end:
        logger.error(
            "validation window is empty (%s .. %s); move --train-end earlier",
            valid_start,
            valid_end,
        )
        return False

    logger.info("feature set : %s", FEATURE_SET_VERSION)
    logger.info("benchmark   : %s", BENCHMARK)
    logger.info("market      : %s (training)", market)
    if eval_market and eval_market != market:
        logger.info("eval market : %s", eval_market)
    logger.info("train       : %s .. %s", train_start, train_end)
    logger.info("valid       : %s .. %s", valid_start, valid_end)
    logger.info("test        : %s .. %s", pred_start, pred_end)

    # CSRankNorm is what makes this a ranking model: it converts the label to
    # a per-day cross-sectional rank, so the model learns relative ordering
    # rather than absolute return, which is far less regime-dependent.
    #
    # The A-share version also ran DropSuspensionGapLabel and
    # MaskUntradableEntry here. Neither applies: US equities have no trading
    # suspensions of the A-share kind, and no daily price limits that make a
    # printed open un-buyable.
    # IndustryRelative is a feature transform, so when enabled it must run on
    # both paths -- the model needs the same columns at prediction time that it
    # saw in training. Off by default: measured, did not help. See
    # ENABLE_EXTRA_TRANSFORMS in us_qlib_handler.py.
    from us_qlib_handler import ENABLE_EXTRA_TRANSFORMS

    extra_processors = (
        [{"class": "IndustryRelative", "module_path": "us_qlib_handler"}]
        if ENABLE_EXTRA_TRANSFORMS
        else []
    )

    learn_processors = [
        *extra_processors,
        # Must precede DropnaLabel: this writes the NaNs that DropnaLabel
        # then removes. Reversed, the corrupt rows survive into training.
        {
            "class": "MaskExtremeLabel",
            "module_path": "us_qlib_handler",
            "kwargs": {"max_abs": MAX_ABS_LABEL},
        },
        {"class": "DropnaLabel"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ]

    try:
        handler = Alpha158US(
            start_time=train_start,
            end_time=pred_end,
            fit_start_time=train_start,
            fit_end_time=train_end,
            instruments=market,
            label_horizon=label_horizon,
            label_mode="return",
            # Without this the model trains on eight columns that do not exist
            # at prediction time.
            infer_processors=extra_processors,
            learn_processors=learn_processors,
        )

        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (train_start, train_end),
                "valid": (valid_start, valid_end),
                "test": (pred_start, pred_end),
            },
        )
        logger.info("dataset built")
    except Exception as exc:
        logger.exception("dataset construction failed: %s", exc)
        return False

    # Before fitting, so a dead column costs seconds rather than a full run.
    # The test segment is the one pred.pkl is written from.
    if not check_feature_coverage(dataset, "test"):
        logger.error("refusing to train: predictions would be scored on dead features")
        return False

    try:
        model = LGBModel(**LGB_PARAMS)
        logger.info("training LightGBM (this takes a few minutes)...")
        if fixed_trees:
            logger.info("fixed capacity: %d trees, no early stopping", fixed_trees)
            fit_fixed_capacity(model, dataset, fixed_trees)
        else:
            logger.info("early stopping on the validation segment")
            model.fit(dataset)
        num_trees = int(model.model.num_trees())
        logger.info("training complete (%d trees)", num_trees)
    except Exception as exc:
        logger.exception("training failed: %s", exc)
        return False

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_set_version": FEATURE_SET_VERSION,
        "benchmark": BENCHMARK,
        "market": market,
        "label_horizon": label_horizon,
        "segments": {
            "train": [train_start, train_end],
            "valid": [valid_start, valid_end],
            "test": [pred_start, pred_end],
        },
        "lgb_params": {k: v for k, v in LGB_PARAMS.items()},
        # Without early stopping best_iteration is always 0, so the tree count
        # is recorded separately. fixed_trees None means early stopping ran.
        "fixed_trees": int(fixed_trees) if fixed_trees else None,
        "num_trees": num_trees,
        "evaluation": {},
    }

    restrict_to = None
    if eval_market and eval_market != market:
        restrict_to = load_market_symbols(qlib_data_dir, eval_market)
        if restrict_to is None:
            logger.error(
                "evaluation market %s has no instruments file; refusing to "
                "score the full training universe under its name",
                eval_market,
            )
            return False
        metrics["eval_market"] = eval_market

    for segment in ("valid", "test"):
        result = evaluate_segment(model, dataset, segment, restrict_to=restrict_to)
        if result:
            metrics["evaluation"][segment] = result

    try:
        prediction = model.predict(dataset, segment="test")
        if isinstance(prediction, pd.DataFrame):
            prediction = prediction.iloc[:, 0]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        prediction.to_pickle(output_path)
        logger.info("predictions saved: %s (%d rows)", output_path, len(prediction))

        # Sidecar recording which universe this model was validated on, so the
        # consumer can warn rather than silently score a universe the model was
        # never shown to work on.
        test_metrics = metrics["evaluation"].get("test", {})
        test_rank_ic = test_metrics.get("rank_ic")
        test_icir = test_metrics.get("rank_icir")

        # A single split cannot establish significance -- walk-forward is what
        # does that -- so this flag only reports whether this run cleared the
        # weak-signal floor. It is a hint for the consumer, not a verdict.
        validated = (
            bool(test_rank_ic is not None and test_rank_ic >= 0.02)
        )

        sidecar = {
            "generated_at": metrics["generated_at"],
            "feature_set_version": metrics["feature_set_version"],
            "market": market,
            "eval_market": eval_market or market,
            "label_horizon": label_horizon,
            "test_rank_ic": test_rank_ic,
            "test_rank_icir": test_icir,
            "validated": validated,
            "note": (
                "validated is a single-split heuristic (test Rank IC >= 0.02), "
                "not a significance test. See docs/ml-findings.md for the "
                "walk-forward results that actually settle this."
            ),
        }
        output_path.with_suffix(".meta.json").write_text(
            json.dumps(sidecar, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        logger.exception("prediction failed: %s", exc)
        return False

    model_path = model_path or Path("model_us.pkl")
    try:
        import pickle

        with open(model_path, "wb") as handle:
            pickle.dump(model, handle)
        logger.info("model saved: %s", model_path)
    except Exception as exc:
        logger.warning("could not save the model: %s", exc)

    metrics_path = metrics_path or Path("train.metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("metrics saved: %s", metrics_path)

    test_metrics = metrics["evaluation"].get("test")
    if test_metrics:
        rank_ic = test_metrics["rank_ic"]
        # Rough field convention for daily equity models: below 0.02 is noise,
        # 0.03-0.05 is a usable signal, above 0.05 is strong. Stated so a
        # number in the log can be judged without hunting for a reference.
        if rank_ic < 0.02:
            verdict = "weak -- close to noise"
        elif rank_ic < 0.05:
            verdict = "usable"
        else:
            verdict = "strong"
        logger.info("test Rank IC = %+.4f (%s)", rank_ic, verdict)

    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a LightGBM ranking model on the Qlib US dataset"
    )
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument(
        "--train-end",
        default=None,
        help="Default: today minus the reserved test/validation/embargo window",
    )
    parser.add_argument("--pred-days", type=int, default=DEFAULT_PRED_DAYS)
    parser.add_argument("--valid-days", type=int, default=DEFAULT_VALID_DAYS)
    parser.add_argument("--embargo-days", type=int, default=DEFAULT_EMBARGO_DAYS)
    parser.add_argument("--market", default="sp500", help="Training universe")
    parser.add_argument(
        "--eval-market",
        default=None,
        help=(
            "Score on this universe instead of the training one. Answers "
            "whether a model trained on a wide cross-section transfers to "
            "the narrower set actually traded"
        ),
    )
    parser.add_argument("--label-horizon", type=int, default=LABEL_HORIZON)
    parser.add_argument("--output", default="pred.pkl")
    parser.add_argument("--model-output", default="model_us.pkl")
    parser.add_argument("--metrics-output", default="train.metrics.json")
    parser.add_argument("--qlib-data-dir", default=QLIB_DATA_DIR)
    parser.add_argument(
        "--fixed-trees",
        type=int,
        default=DEFAULT_FIXED_TREES,
        help="Grow exactly this many trees; 0 falls back to early stopping",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds()

    if not check_data_dir(args.qlib_data_dir, args.market):
        sys.exit(1)

    train_end = args.train_end or default_train_end(
        pred_days=args.pred_days,
        valid_days=args.valid_days,
        embargo_days=args.embargo_days,
    )

    # The test window starts one embargo after validation ends and runs to
    # today; the tail simply has no forward label yet and drops out in
    # evaluation.
    valid_start, valid_end = derive_valid_period(
        train_end=train_end,
        pred_start=(datetime.now()).strftime("%Y-%m-%d"),
        valid_days=args.valid_days,
        embargo_days=args.embargo_days,
    )
    pred_start = (
        datetime.strptime(valid_end, "%Y-%m-%d") + timedelta(days=args.embargo_days)
    ).strftime("%Y-%m-%d")
    pred_end = datetime.now().strftime("%Y-%m-%d")

    started = datetime.now()

    ok = train(
        train_start=args.train_start,
        train_end=train_end,
        pred_start=pred_start,
        pred_end=pred_end,
        valid_start=valid_start,
        valid_end=valid_end,
        output_path=Path(args.output),
        qlib_data_dir=args.qlib_data_dir,
        market=args.market,
        eval_market=args.eval_market,
        label_horizon=args.label_horizon,
        model_path=Path(args.model_output),
        metrics_path=Path(args.metrics_output),
        fixed_trees=args.fixed_trees,
    )

    elapsed = (datetime.now() - started).total_seconds()
    logger.info("finished in %.0fs", elapsed)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
