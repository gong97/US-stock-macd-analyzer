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


def _prediction_series(
    days: int = 3, names: int = 20, end: pd.Timestamp | None = None
) -> pd.Series:
    """Predictions ending *end* (default: today), as training writes them."""
    end = end if end is not None else pd.Timestamp.today().normalize()
    index = pd.MultiIndex.from_product(
        [
            pd.date_range(end=end, periods=days, freq="D"),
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
    path = tmp_path / "old.pkl"
    _prediction_series(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=200)).to_pickle(path)

    prediction, status = predictor.load_predictions_with_status(path)
    assert prediction is None
    assert status["state"] == "stale"


def test_age_comes_from_the_dates_inside_not_the_file_time(tmp_path: Path) -> None:
    """The bug this replaced: a freshly copied old file passed on its mtime.

    Written just now, so its mtime is new -- but its predictions end 200 days
    ago, and that is what decides.
    """
    path = tmp_path / "copied.pkl"
    old_end = pd.Timestamp.today().normalize() - pd.Timedelta(days=200)
    _prediction_series(end=old_end).to_pickle(path)

    _, status = predictor.load_predictions_with_status(path)
    assert status["state"] == "stale"
    assert status["as_of"] == old_end.strftime("%Y-%m-%d")


def test_old_mtime_on_fresh_content_still_loads(tmp_path: Path) -> None:
    """The converse: an old file timestamp does not reject current predictions."""
    import os

    path = tmp_path / "fresh.pkl"
    _prediction_series().to_pickle(path)
    ancient = (datetime.now() - timedelta(days=200)).timestamp()
    os.utime(path, (ancient, ancient))

    assert predictor.load_predictions(path) is not None


def test_fresh_predictions_load(tmp_path: Path) -> None:
    path = tmp_path / "fresh.pkl"
    _prediction_series().to_pickle(path)

    loaded = predictor.load_predictions(path)
    assert loaded is not None
    assert len(loaded) == 60


def test_only_the_newest_date_is_ranked() -> None:
    """A name whose last row is older must not join today's cross-section."""
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-06-01"), "OLD"),
            (pd.Timestamp("2026-06-01"), "AAPL"),
            (pd.Timestamp("2026-06-02"), "AAPL"),
        ],
        names=["datetime", "instrument"],
    )
    series = pd.Series([0.99, 0.10, 0.20], index=index)

    assert predictor.latest_scores(series) == {"AAPL": pytest.approx(0.20)}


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


# ── The overlay must not switch itself on ─────────────────────────────────────
# It previously defaulted to "pred_broad.pkl", so a leftover file in the working
# directory silently enabled ML confirmation -- including on the S&P 500, where
# it measured t=0.81. Verified live before the fix: 12/12 tickers got ranks.


def test_overlay_is_off_when_unset_even_with_a_file_present(
    tmp_path: Path, monkeypatch
) -> None:
    """The exact bug: a prediction file in the working directory is not consent."""
    monkeypatch.chdir(tmp_path)
    _prediction_series().to_pickle(tmp_path / "pred_broad.pkl")
    monkeypatch.setattr(predictor, "DEFAULT_PRED_PATH", "")

    assert predictor.load_predictions() is None
    assert predictor.get_ml_ranks(["S000", "S001", "S002"]) == {}


def test_explicit_path_enables_the_overlay(tmp_path: Path) -> None:
    path = tmp_path / "pred.pkl"
    _prediction_series(days=1, names=40).to_pickle(path)

    ranks = predictor.get_ml_ranks(["S000", "S010"], pred_path=path)
    assert len(ranks) == 2


def test_status_distinguishes_off_from_failed(tmp_path: Path, monkeypatch) -> None:
    """Off needs no mention; asked-for-but-failed must reach the report."""
    monkeypatch.setattr(predictor, "DEFAULT_PRED_PATH", "")
    _, off = predictor.get_ml_overlay(["S000"])
    assert off["state"] == "off"
    assert predictor.describe_ml_status(off) is None

    _, missing = predictor.get_ml_overlay(["S000"], pred_path=tmp_path / "typo.pkl")
    assert missing["state"] == "missing"
    assert "NOT APPLIED" in predictor.describe_ml_status(missing)


def test_working_overlay_reports_its_date(tmp_path: Path) -> None:
    path = tmp_path / "pred.pkl"
    _prediction_series(days=1, names=40).to_pickle(path)

    ranks, status = predictor.get_ml_overlay(["S000", "S010"], pred_path=path)
    notice = predictor.describe_ml_status(status)

    assert len(ranks) == 2
    assert status["state"] == "ok"
    assert pd.Timestamp.today().strftime("%Y-%m-%d") in notice
    assert "2/2 watchlist names ranked" in notice


def test_watchlist_absent_from_the_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "pred.pkl"
    _prediction_series(days=1, names=40).to_pickle(path)

    ranks, status = predictor.get_ml_overlay(["NOPE"], pred_path=path)
    assert ranks == {}
    assert status["state"] == "thin"


def test_a_configured_path_that_is_missing_warns(tmp_path: Path, caplog) -> None:
    """Silent disabling would hide a typo in the environment variable."""
    with caplog.at_level("WARNING"):
        assert predictor.load_predictions(tmp_path / "typo.pkl") is None

    assert any("does not exist" in record.message for record in caplog.records)


# ── Universe metadata ─────────────────────────────────────────────────────────


def test_metadata_is_read_from_the_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "pred.pkl"
    _prediction_series().to_pickle(path)
    (tmp_path / "pred.meta.json").write_text(
        '{"market": "broad", "eval_market": "sp500", "test_rank_ic": 0.0291,'
        ' "validated": true}',
        encoding="utf-8",
    )

    metadata = predictor.load_prediction_metadata(path)
    assert metadata["market"] == "broad"
    assert metadata["eval_market"] == "sp500"


def test_missing_sidecar_is_tolerated(tmp_path: Path) -> None:
    """Predictions written before the sidecar existed must still load."""
    path = tmp_path / "pred.pkl"
    _prediction_series().to_pickle(path)

    assert predictor.load_prediction_metadata(path) is None
    assert predictor.load_predictions(path) is not None


def test_unvalidated_configuration_warns_loudly(tmp_path: Path, caplog) -> None:
    """Applying a model that did not validate is the failure being guarded."""
    path = tmp_path / "pred.pkl"
    _prediction_series().to_pickle(path)
    (tmp_path / "pred.meta.json").write_text(
        '{"market": "broad", "eval_market": "sp500", "test_rank_ic": 0.0082,'
        ' "validated": false}',
        encoding="utf-8",
    )

    with caplog.at_level("WARNING"):
        predictor.warn_on_universe_mismatch(path, ["AAPL"])

    messages = " ".join(record.message for record in caplog.records)
    assert "did NOT validate" in messages
    assert "ml-findings" in messages


def test_validated_configuration_is_reported_without_alarm(
    tmp_path: Path, caplog
) -> None:
    path = tmp_path / "pred.pkl"
    _prediction_series().to_pickle(path)
    (tmp_path / "pred.meta.json").write_text(
        '{"market": "broad", "eval_market": "broad", "test_rank_ic": 0.0386,'
        ' "validated": true}',
        encoding="utf-8",
    )

    with caplog.at_level("WARNING"):
        predictor.warn_on_universe_mismatch(path, ["AAPL"])

    assert not [r for r in caplog.records if r.levelname == "WARNING"]


# ── The guardrails must survive the change ────────────────────────────────────


def test_guardrails_are_unchanged_by_the_gating_work() -> None:
    """Re-asserted here because these are the rules that must never regress."""
    assert apply_ml_confirmation(0.0, "-", ml_rank=0.99)[0] == 0.0
    assert apply_ml_confirmation(3.0, "Danger", ml_rank=0.99)[0] == 0.0
