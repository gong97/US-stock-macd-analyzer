"""Tests for ML confirmation and the prediction bridge.

Two invariants carry most of the weight here, and both are about what the
model is *not* allowed to do: it cannot originate a buy signal, and it cannot
override a danger flag. Everything else is presentation.
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import us_qlib_predictor as predictor
from signal_detector import apply_ml_confirmation, final_signal_label


# ── The two guardrails ────────────────────────────────────────────────────────


def test_model_cannot_create_a_signal_from_nothing() -> None:
    """A top-ranked name with no technical setup stays at zero.

    A cross-sectional rank always has a top quintile, including on days when
    nothing is worth buying. Letting the rank originate a signal would surface
    five names every single day regardless of the tape.
    """
    score, adjustment, status = apply_ml_confirmation(0.0, "-", ml_rank=0.99)

    assert score == 0.0
    assert adjustment == 0
    assert status == "no_technical_setup"


def test_danger_beats_the_model() -> None:
    """High relative volume in a high zone means do not touch it."""
    for label in ("Danger", "Extreme Danger"):
        score, adjustment, status = apply_ml_confirmation(3.0, label, ml_rank=0.99)
        assert score == 0.0
        assert adjustment == 0
        assert status == "blocked_by_danger"


# ── Adjustment behaviour ──────────────────────────────────────────────────────


def test_top_quintile_confirms() -> None:
    score, adjustment, status = apply_ml_confirmation(2.0, "Strong Buy", ml_rank=0.85)
    assert score == 3.0
    assert adjustment == 1
    assert status == "confirmed"


def test_bottom_quintile_downgrades() -> None:
    score, adjustment, status = apply_ml_confirmation(2.0, "Strong Buy", ml_rank=0.10)
    assert score == 1.0
    assert adjustment == -1
    assert status == "downgraded"


def test_middle_ranks_do_not_interfere() -> None:
    for rank in (0.25, 0.5, 0.75):
        score, adjustment, status = apply_ml_confirmation(2.0, "Buy", ml_rank=rank)
        assert score == 2.0
        assert adjustment == 0
        assert status == "neutral"


def test_thresholds_are_symmetric() -> None:
    """Asymmetric thresholds would inflate scores across the watchlist."""
    from signal_detector import ML_BEARISH_RANK, ML_BULLISH_RANK

    assert ML_BULLISH_RANK == pytest.approx(1.0 - ML_BEARISH_RANK)


def test_downgrade_cannot_go_negative() -> None:
    score, _, _ = apply_ml_confirmation(0.5, "Watch", ml_rank=0.01)
    assert score == 0.0


def test_missing_rank_leaves_the_signal_alone() -> None:
    """No model must mean no change, not a penalty."""
    for rank in (None, float("nan")):
        score, adjustment, status = apply_ml_confirmation(2.0, "Buy", ml_rank=rank)
        assert score == 2.0
        assert adjustment == 0
        assert status == "ml_unavailable"


# ── Labels ────────────────────────────────────────────────────────────────────


def test_labels_distinguish_agreement_from_silence() -> None:
    """'The model agreed' and 'the model had no opinion' must not look alike."""
    confirmed = final_signal_label(3.0, "confirmed", "Strong Buy")
    silent = final_signal_label(2.0, "ml_unavailable", "Strong Buy")

    assert confirmed != silent
    assert "ML" in confirmed
    assert silent == "Strong Buy"


def test_full_downgrade_is_stated_plainly() -> None:
    assert final_signal_label(0.0, "downgraded", "Watch") == "ML downgraded to no-trade"


def test_danger_label_is_preserved() -> None:
    """The reason for the block must survive into the report."""
    assert final_signal_label(0.0, "blocked_by_danger", "Danger") == "Danger"


# ── Percentile ranking ────────────────────────────────────────────────────────


def test_ranks_span_zero_to_one() -> None:
    """plain rank(pct=True) never reaches 0, so the weakest name would escape
    the bearish threshold entirely."""
    scores = {f"S{i}": float(i) for i in range(20)}
    ranks = predictor.scores_to_percentile_ranks(scores)

    assert min(ranks.values()) == pytest.approx(0.0)
    assert max(ranks.values()) == pytest.approx(1.0)


def test_ranking_preserves_order() -> None:
    scores = {"LOW": 0.01, "MID": 0.05, "HIGH": 0.09}
    ranks = predictor.scores_to_percentile_ranks(scores, min_universe=3)

    assert ranks["LOW"] < ranks["MID"] < ranks["HIGH"]


def test_small_universe_produces_no_ranks() -> None:
    """With five names the 'top 20%' is one stock, chosen by noise."""
    assert predictor.scores_to_percentile_ranks({f"S{i}": float(i) for i in range(5)}) == {}


def test_non_finite_scores_are_dropped() -> None:
    scores = {f"S{i}": float(i) for i in range(15)}
    scores["BAD"] = float("nan")
    scores["ALSO_BAD"] = float("inf")

    ranks = predictor.scores_to_percentile_ranks(scores)

    assert "BAD" not in ranks
    assert "ALSO_BAD" not in ranks
    assert len(ranks) == 15


# ── Loading predictions ───────────────────────────────────────────────────────


def _prediction_series(days: int = 3, names: int = 20) -> pd.Series:
    index = pd.MultiIndex.from_product(
        [
            pd.date_range("2026-01-01", periods=days, freq="B"),
            [f"S{i:03d}" for i in range(names)],
        ],
        names=["datetime", "instrument"],
    )
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(size=len(index)), index=index)


def test_missing_file_is_not_an_error(tmp_path: Path) -> None:
    """No model must degrade the report, not break it."""
    assert predictor.load_predictions(tmp_path / "absent.pkl") is None


def test_stale_predictions_are_ignored(tmp_path: Path) -> None:
    """A stale model ranks names on conditions that no longer hold."""
    import os

    path = tmp_path / "old.pkl"
    _prediction_series().to_pickle(path)

    ancient = (datetime.now() - timedelta(days=200)).timestamp()
    os.utime(path, (ancient, ancient))

    assert predictor.load_predictions(path) is None


def test_fresh_predictions_load(tmp_path: Path) -> None:
    path = tmp_path / "fresh.pkl"
    _prediction_series().to_pickle(path)

    loaded = predictor.load_predictions(path)
    assert loaded is not None
    assert len(loaded) == 60


def test_latest_score_per_symbol_is_used() -> None:
    """Averaging the window would blend a three-month-old ranking into today."""
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-01", "2026-06-01"]), ["AAPL"]],
        names=["datetime", "instrument"],
    )
    series = pd.Series([0.10, 0.90], index=index)

    assert predictor.latest_scores(series)["AAPL"] == pytest.approx(0.90)


def test_ranks_are_computed_over_the_full_universe(tmp_path: Path) -> None:
    """A watchlist of 20 ranked against itself is a different statistic than
    the 3,000-name ordering the model was trained to produce."""
    path = tmp_path / "pred.pkl"
    _prediction_series(days=1, names=100).to_pickle(path)

    ranks = predictor.get_ml_ranks(["S000", "S050", "S099"], pred_path=path)

    assert set(ranks) == {"S000", "S050", "S099"}
    # Ranked against 100 names, three arbitrary picks will not span 0..1.
    assert not (min(ranks.values()) == 0.0 and max(ranks.values()) == 1.0)


def test_rank_descriptions_cover_the_range() -> None:
    assert predictor.describe_rank(0.95) == "top quintile"
    assert predictor.describe_rank(0.05) == "bottom quintile"
    assert predictor.describe_rank(0.5) == "middle"
    assert predictor.describe_rank(None) == "n/a"
