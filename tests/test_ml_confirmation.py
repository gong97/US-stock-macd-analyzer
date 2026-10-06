"""Tests for the prediction bridge: loading, freshness and percentile ranks.

The model's rank is a weak reference and never changes a score or a label
(2026-10-06), so the confirm / downgrade rules and their tests are gone.
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import us_qlib_predictor as predictor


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


# ── The rank is a weak reference ──────────────────────────────────────────────


def test_rank_is_attached_but_never_changes_a_score_or_label(monkeypatch) -> None:
    """2026-10-06: shown like the A-share weak references, never scored."""
    import copy

    import us_macd_webapp

    monkeypatch.setattr(
        predictor, "get_ml_overlay",
        lambda tickers: ({"AAA": 0.99, "BBB": 0.01}, {"state": "ok", "detail": "as of 2026-10-02", "as_of": "2026-10-02"}),
    )
    results = [
        {"ticker": "AAA", "skills": {"composite_score": 2.0, "danger": None}, "signal": "buy"},
        {"ticker": "BBB", "skills": {"composite_score": 3.0, "danger": "Extreme Danger"}, "signal": "-"},
    ]
    before = copy.deepcopy(results)
    us_macd_webapp.enrich_with_ml_ranks(results)

    for got, was in zip(results, before):
        added = set(got) - set(was)
        assert added == {"ml_rank", "ml_rank_label"}
        assert {k: got[k] for k in was} == was
    assert results[0]["ml_rank"] == 0.99
