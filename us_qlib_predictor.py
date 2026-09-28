"""Bridge between the trained Qlib model and the daily MACD report.

Reads the predictions written by us_train_qlib_model.py and turns them into
per-ticker cross-sectional ranks the signal layer can act on.

Why ranks rather than the raw score: the label goes through CSRankNorm during
training, so the model outputs a relative ordering, not a predicted return.
A raw score of 0.03 means nothing on its own -- what it means is "this name
ranks above that one today". Converting to a percentile makes that explicit
and stops the number being read as an expected 3%.

The model is never required. Every function degrades to "no ML opinion" when
predictions are missing or stale, because the MACD report has to keep working
whether or not anyone has retrained recently.

**Off unless explicitly enabled.** Set US_QLIB_PRED_PATH to activate it. It
used to default to "pred_broad.pkl", which meant a leftover file in the working
directory silently switched the overlay on -- including on the S&P 500, where
walk-forward measured Rank IC +0.007 (t=1.09, 5/9 windows positive) against
+0.029 (t=4.57, 8/9) on the broad universe the model was trained for (60 trees,
re-measured 2026-09-28). An
overlay that activates itself on a universe where it does not work is worse
than no overlay, because the report looks the same either way.

See docs/ml-findings.md for the measurements and the literature explaining
why large-cap technical signals are weak.

Typical use:
    US_QLIB_PRED_PATH=pred_broad.pkl python us_macd_webapp.py --run-report-now

    from us_qlib_predictor import get_ml_ranks
    ranks = get_ml_ranks(["AAPL", "MSFT", "NVDA"])
    # -> {"AAPL": 0.82, "MSFT": 0.41, "NVDA": 0.97}   0 = weakest, 1 = strongest
    # -> {} when US_QLIB_PRED_PATH is unset
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Path to the predictions, or empty to disable ML confirmation entirely.
#
# Deliberately empty by default. The alternative -- defaulting to a filename --
# means the overlay turns itself on whenever that file happens to exist, which
# is how it came to be running on the S&P 500 despite measuring t=0.81 there.
DEFAULT_PRED_PATH = os.environ.get("US_QLIB_PRED_PATH", "").strip()

# Predictions older than this are ignored.
#
# The model ranks on features computed from recent price action, so a stale
# file ranks names on conditions that no longer hold. Walk-forward measured
# second-half retention at 54% over a ~5-month window, i.e. the edge roughly
# halves within months -- 30 days keeps well inside that.
MAX_PRED_AGE_DAYS = int(os.environ.get("ML_MAX_PRED_AGE_DAYS", "30"))

# Below this many usable scores, percentile ranks are not produced.
#
# With 5 names the "top 20%" is one stock, and whichever it is will be called
# a confirmation. A rank needs a real cross-section behind it to mean anything.
MIN_RANK_UNIVERSE = int(os.environ.get("ML_MIN_RANK_UNIVERSE", "10"))


def load_prediction_metadata(pred_path: str | Path) -> dict | None:
    """Read the sidecar recording which universe these predictions were made for.

    Written by us_train_qlib_model.py next to the predictions. Absent for files
    produced before this existed, in which case the universe cannot be checked
    and the caller proceeds without that guard.
    """
    meta_path = Path(pred_path).with_suffix(".meta.json")
    if not meta_path.is_file():
        return None

    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("could not read %s: %s", meta_path, exc)
        return None


def _status(state: str, detail: str, as_of: str | None = None) -> dict:
    """Why the overlay did or did not apply, for the report as well as the log.

    The states other than "off" and "ok" all mean the user asked for the
    overlay and is not getting it. Before this existed they collapsed into the
    same "ml_unavailable" as a disabled overlay, so a report built on a
    months-old model looked identical to a technical-only one.
    """
    return {"state": state, "detail": detail, "as_of": as_of}


def latest_prediction_date(prediction: pd.Series) -> pd.Timestamp | None:
    """Newest date inside the predictions -- what "how old is this" must mean."""
    if not isinstance(prediction.index, pd.MultiIndex):
        return None
    if "datetime" not in prediction.index.names:
        return None
    dates = pd.to_datetime(prediction.index.get_level_values("datetime"))
    return None if len(dates) == 0 else dates.max()


def load_predictions_with_status(
    pred_path: str | Path | None = None,
) -> tuple[pd.Series | None, dict]:
    """Load the prediction Series and say why it is or is not usable.

    Returns (None, status) rather than raising: a disabled, absent or stale
    model must degrade the report to technical-only, not break it.

    Age is read from the newest date *inside* the file, not from its
    modification time. Copying, downloading or checking the file out resets
    mtime, which made a months-old prediction look fresh; the prediction's
    own dates cannot drift like that.
    """
    resolved = pred_path or DEFAULT_PRED_PATH

    # Disabled is the default. Logged at debug, not warning: running without
    # the overlay is the normal supported configuration, not a problem.
    if not resolved:
        logger.debug(
            "ML confirmation disabled (US_QLIB_PRED_PATH unset); "
            "signals stay technical-only"
        )
        return None, _status("off", "US_QLIB_PRED_PATH is not set")

    path = Path(resolved)

    if not path.is_file():
        logger.warning(
            "US_QLIB_PRED_PATH points at %s, which does not exist; "
            "running technical-only",
            path,
        )
        return None, _status("missing", f"{path} does not exist")

    try:
        prediction = pd.read_pickle(path)
    except Exception as exc:
        logger.warning("could not read %s: %s", path, exc)
        return None, _status("unreadable", f"could not read {path.name}: {exc}")

    if isinstance(prediction, pd.DataFrame):
        if prediction.shape[1] == 0:
            logger.warning("%s has no columns", path)
            return None, _status("unreadable", f"{path.name} has no columns")
        prediction = prediction.iloc[:, 0]

    if not isinstance(prediction, pd.Series) or prediction.empty:
        logger.warning("%s did not contain a usable prediction series", path)
        return None, _status("unreadable", f"{path.name} holds no prediction series")

    last_date = latest_prediction_date(prediction)
    if last_date is None:
        logger.warning("%s has no datetime level; cannot tell its age", path)
        return None, _status("unreadable", f"{path.name} has no prediction dates")

    as_of = last_date.strftime("%Y-%m-%d")
    age_days = (pd.Timestamp(date.today()) - last_date.normalize()).days
    if age_days > MAX_PRED_AGE_DAYS:
        logger.warning(
            "ML predictions end %s, %d days ago (limit %d); ignoring them. "
            "Retrain with: python us_train_qlib_model.py --market broad",
            as_of, age_days, MAX_PRED_AGE_DAYS,
        )
        return None, _status(
            "stale",
            f"predictions end {as_of}, {age_days} days ago (limit {MAX_PRED_AGE_DAYS})",
            as_of,
        )

    logger.info(
        "loaded %d ML predictions from %s (as of %s, %d days old)",
        len(prediction), path, as_of, age_days,
    )
    return prediction, _status("ok", f"as of {as_of} ({age_days} days old)", as_of)


def load_predictions(pred_path: str | Path | None = None) -> pd.Series | None:
    """Load the prediction Series, or None if unusable. See load_predictions_with_status."""
    prediction, _ = load_predictions_with_status(pred_path)
    return prediction


def latest_scores(
    prediction: pd.Series, symbols: list[str] | None = None
) -> dict[str, float]:
    """Take each symbol's score on the newest date from a (datetime, instrument) Series.

    The prediction file spans a whole test window; only the newest date
    describes today. Taking a mean over the window instead would blend a
    ranking from three months ago into today's decision.

    Only the newest date's cross-section is used, not each name's own last
    row. A name that dropped out of the data weeks ago would otherwise carry
    its old score into today's percentile ranking, against names scored on a
    different day. Such a name gets no score, which reads as "no ML opinion".
    """
    if prediction is None or prediction.empty:
        return {}

    if not isinstance(prediction.index, pd.MultiIndex):
        logger.warning("prediction index is not (datetime, instrument)")
        return {}

    frame = prediction.rename("score").reset_index()
    columns = {str(c).lower(): c for c in frame.columns}

    datetime_col = columns.get("datetime")
    instrument_col = columns.get("instrument")
    if datetime_col is None or instrument_col is None:
        logger.warning("prediction index lacks datetime/instrument levels")
        return {}

    frame = frame.dropna(subset=["score"])
    if frame.empty:
        return {}

    newest = frame[datetime_col].max()
    latest = frame[frame[datetime_col] == newest]

    scores = {
        str(row[instrument_col]): float(row["score"])
        for _, row in latest.iterrows()
    }

    if symbols is not None:
        wanted = {s.strip().upper() for s in symbols}
        scores = {k: v for k, v in scores.items() if k.upper() in wanted}

    return scores


def scores_to_percentile_ranks(
    scores: dict[str, float], min_universe: int | None = None
) -> dict[str, float]:
    """Convert same-day scores into 0..1 cross-sectional ranks.

    0.00 = weakest, 1.00 = strongest.

    Returns {} when the universe is too small, rather than manufacturing a
    top and bottom quintile out of a handful of names.
    """
    if min_universe is None:
        min_universe = MIN_RANK_UNIVERSE

    clean = {
        symbol: float(score)
        for symbol, score in (scores or {}).items()
        if score is not None and np.isfinite(score)
    }

    if len(clean) < min_universe:
        logger.warning(
            "only %d usable ML score(s), need %d for ranking; "
            "ML confirmation disabled for this run",
            len(clean), min_universe,
        )
        return {}

    series = pd.Series(clean, dtype="float64")

    # Plain rank(pct=True) never reaches 0, so the weakest name would still
    # score above the bearish threshold. This form pins min to 0 and max to 1.
    ordinal = series.rank(method="average")
    percentile = (ordinal - 1.0) / (len(series) - 1.0)

    return {str(symbol): float(rank) for symbol, rank in percentile.items()}


def get_ml_ranks(
    symbols: list[str],
    pred_path: str | Path | None = None,
    universe_from_file: bool = True,
) -> dict[str, float]:
    """Return {symbol: percentile rank} for *symbols*, or {} when unavailable.

    universe_from_file:
        Rank against every name in the prediction file (the default), not just
        the requested handful. This matters: the model was trained to rank
        3,000 names, so a percentile computed over 20 watchlist tickers is a
        different statistic than the one it learned. Ranking against the full
        universe and then reading off the watchlist keeps the meaning intact --
        and a watchlist of 20 would otherwise trip the minimum-universe floor
        on most days.
    """
    ranks, _ = get_ml_overlay(symbols, pred_path, universe_from_file)
    return ranks


def get_ml_overlay(
    symbols: list[str],
    pred_path: str | Path | None = None,
    universe_from_file: bool = True,
) -> tuple[dict[str, float], dict]:
    """get_ml_ranks plus the status the report shows. See load_predictions_with_status."""
    prediction, status = load_predictions_with_status(pred_path)
    if prediction is None:
        return {}, status

    warn_on_universe_mismatch(pred_path or DEFAULT_PRED_PATH, symbols)

    if universe_from_file:
        all_scores = latest_scores(prediction)
        ranks = scores_to_percentile_ranks(all_scores)
        wanted = {s.strip().upper() for s in symbols}
        ranks = {k: v for k, v in ranks.items() if k.upper() in wanted}
    else:
        all_scores = latest_scores(prediction, symbols)
        ranks = scores_to_percentile_ranks(all_scores)

    if not ranks:
        # Loaded fine, but nothing to rank: too thin a cross-section on the
        # newest date, or none of the watchlist is in the file.
        return {}, _status(
            "thin",
            f"{len(all_scores)} name(s) scored on {status['as_of']}, "
            f"none ranked for this watchlist",
            status["as_of"],
        )

    status = dict(status)
    status["detail"] += f"; {len(ranks)}/{len(symbols)} watchlist names ranked"
    return ranks, status


def describe_ml_status(status: dict | None) -> str | None:
    """One report line for the overlay's state, or None when it is simply off.

    Off is the default and needs no mention. Everything else does: "ok" so the
    reader knows which day's model is speaking, and the failure states because
    the user asked for the overlay and the report would otherwise look exactly
    like one where they had not.
    """
    if not status or status.get("state") == "off":
        return None
    if status.get("state") == "ok":
        return f"ML overlay: predictions {status['detail']}"
    return f"ML overlay NOT APPLIED ({status['state']}): {status['detail']}"


def warn_on_universe_mismatch(pred_path: str | Path, symbols: list[str]) -> None:
    """Warn when scoring names outside the universe the model was validated on.

    A model validated on one universe can be applied to another without any
    error surfacing -- that is exactly how the S&P 500 came to be scored by a
    model whose measured Rank IC there was +0.008 (t=0.81). The metadata makes
    the mismatch visible instead of leaving it to memory.
    """
    metadata = load_prediction_metadata(pred_path)
    if not metadata:
        return

    eval_market = metadata.get("eval_market") or metadata.get("market")
    measured = metadata.get("test_rank_ic")
    significant = metadata.get("validated")

    if significant is False:
        logger.warning(
            "these predictions come from a configuration that did NOT validate "
            "(market=%s, eval_market=%s, test Rank IC %s). Using them to adjust "
            "signals is not supported by the evidence -- see docs/ml-findings.md",
            metadata.get("market"),
            eval_market,
            f"{measured:+.4f}" if isinstance(measured, (int, float)) else "unknown",
        )
        return

    logger.info(
        "ML predictions: trained on %s, validated on %s%s",
        metadata.get("market", "unknown"),
        eval_market or "unknown",
        f", test Rank IC {measured:+.4f}" if isinstance(measured, (int, float)) else "",
    )


def describe_rank(rank: float | None) -> str:
    """One-word reading of a percentile rank, for the report."""
    if rank is None or not np.isfinite(rank):
        return "n/a"
    if rank >= 0.8:
        return "top quintile"
    if rank >= 0.6:
        return "above median"
    if rank > 0.4:
        return "middle"
    if rank > 0.2:
        return "below median"
    return "bottom quintile"
