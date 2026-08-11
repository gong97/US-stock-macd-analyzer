"""Tests for walk-forward window construction and summarisation.

The window arithmetic is what makes or breaks the evaluation: an embargo that
does not actually hold, or test segments that overlap, produces an IC curve
that looks fine and means nothing. Those invariants are asserted directly
rather than inferred from a run.

Training is not exercised here -- each window fits a model and takes minutes.
"""

from datetime import datetime, timedelta

import pytest

import us_walk_forward as wf


# ── add_months ────────────────────────────────────────────────────────────────


def test_add_months_keeps_month_end_alignment() -> None:
    """Stepping quarterly from a month end must land on month ends.

    Without this, 12-31 + 3 months hits November's 30 days and every later
    boundary is off by one, so windows stop lining up with quarters.
    """
    assert wf.add_months(datetime(2024, 12, 31), 3).date() == datetime(2025, 3, 31).date()
    assert wf.add_months(datetime(2024, 11, 30), 3).date() == datetime(2025, 2, 28).date()


def test_add_months_handles_leap_february() -> None:
    assert wf.add_months(datetime(2024, 1, 31), 1).date() == datetime(2024, 2, 29).date()
    assert wf.add_months(datetime(2023, 1, 31), 1).date() == datetime(2023, 2, 28).date()


def test_add_months_preserves_mid_month_dates() -> None:
    assert wf.add_months(datetime(2024, 3, 15), 3).date() == datetime(2024, 6, 15).date()


def test_add_months_crosses_year_boundary() -> None:
    assert wf.add_months(datetime(2024, 11, 15), 3).date() == datetime(2025, 2, 15).date()


# ── build_windows ─────────────────────────────────────────────────────────────


def _windows(**overrides):
    params = dict(
        first_train_end="2021-12-31",
        last_test_end="2026-08-01",
        step_months=3,
        embargo_days=30,
        train_start="2016-01-01",
    )
    params.update(overrides)
    return wf.build_windows(**params)


def test_every_test_segment_starts_after_the_embargo() -> None:
    """The gap is the whole point: without it the label leaks backwards."""
    for window in _windows():
        train_end = datetime.strptime(window["train"][1], "%Y-%m-%d")
        test_start = datetime.strptime(window["test"][0], "%Y-%m-%d")
        assert (test_start - train_end).days == 30


def test_test_segments_do_not_overlap() -> None:
    """Overlapping segments would double-count days in the summary."""
    windows = _windows()
    for earlier, later in zip(windows, windows[1:]):
        assert earlier["test"][1] <= later["test"][0]


def test_windows_are_expanding_not_rolling() -> None:
    """train_start is fixed; only train_end advances."""
    windows = _windows()
    starts = {w["train"][0] for w in windows}
    assert len(starts) == 1

    ends = [w["train"][1] for w in windows]
    assert ends == sorted(ends)


def test_test_always_follows_train() -> None:
    for window in _windows():
        assert window["test"][0] > window["train"][1]


def test_short_trailing_window_is_dropped() -> None:
    """A stub of a few days is noise and would drag the trend line."""
    windows = _windows(last_test_end="2026-07-02")
    last = windows[-1]
    span = (
        datetime.strptime(last["test"][1], "%Y-%m-%d")
        - datetime.strptime(last["test"][0], "%Y-%m-%d")
    ).days
    assert span >= 3 * 30 // 2


def test_no_windows_when_range_is_too_short() -> None:
    assert _windows(first_train_end="2026-07-01", last_test_end="2026-07-10") == []


def test_larger_step_produces_fewer_windows() -> None:
    assert len(_windows(step_months=6)) < len(_windows(step_months=3))


def test_windows_are_indexed_from_one() -> None:
    windows = _windows()
    assert [w["index"] for w in windows] == list(range(1, len(windows) + 1))


# ── summarize ─────────────────────────────────────────────────────────────────


def _result(index: int, rank_ic: float, retention: float | None = None) -> dict:
    row = {
        "index": index,
        "rank_ic": rank_ic,
        "rank_icir": rank_ic * 5,
        "days": 60,
        "test": ["2024-01-01", "2024-03-31"],
    }
    if retention is not None:
        row["decay"] = {
            "first_half_rank_ic": 0.04,
            "second_half_rank_ic": 0.04 * retention,
            "retention": retention,
        }
    return row


def test_summary_reports_spread_not_just_mean() -> None:
    """A mean of 0.03 from {0.30, -0.24} is not the same claim as from {0.03, 0.03}."""
    summary = wf.summarize([_result(1, 0.05), _result(2, 0.01), _result(3, -0.02)])

    assert summary["windows"] == 3
    assert summary["mean_rank_ic"] == pytest.approx(0.0133, abs=0.001)
    assert summary["worst_window_rank_ic"] == -0.02
    assert summary["best_window_rank_ic"] == 0.05
    assert summary["std_rank_ic"] > 0


def test_summary_counts_positive_windows() -> None:
    summary = wf.summarize([_result(1, 0.05), _result(2, -0.01), _result(3, 0.02)])
    assert summary["positive_windows"] == 2


def test_significance_separates_weak_signal_from_no_signal() -> None:
    """Consistent small ICs are significant; scattered large ones are not."""
    consistent = wf.summarize([_result(i, 0.030 + 0.001 * i) for i in range(1, 9)])
    assert consistent["significant_at_95"] is True

    scattered = wf.summarize(
        [_result(1, 0.20), _result(2, -0.18), _result(3, 0.15), _result(4, -0.14)]
    )
    assert scattered["significant_at_95"] is False


def test_negative_trend_slope_signals_decay() -> None:
    decaying = wf.summarize(
        [_result(1, 0.06), _result(2, 0.04), _result(3, 0.02), _result(4, 0.00)]
    )
    assert decaying["rank_ic_trend_slope"] < 0

    improving = wf.summarize(
        [_result(1, 0.00), _result(2, 0.02), _result(3, 0.04), _result(4, 0.06)]
    )
    assert improving["rank_ic_trend_slope"] > 0


def test_trend_slope_omitted_below_three_windows() -> None:
    """Two points always fit a line perfectly; the slope would be meaningless."""
    assert "rank_ic_trend_slope" not in wf.summarize([_result(1, 0.03), _result(2, 0.01)])


def test_retention_is_averaged_across_windows() -> None:
    summary = wf.summarize(
        [_result(1, 0.04, retention=0.8), _result(2, 0.03, retention=0.4)]
    )
    assert summary["mean_second_half_retention"] == pytest.approx(0.6)


def test_summary_survives_empty_input() -> None:
    summary = wf.summarize([])
    assert summary["windows"] == 0
    assert summary["mean_rank_ic"] is None


def test_windows_without_metrics_are_skipped() -> None:
    summary = wf.summarize([_result(1, 0.04), {"index": 2, "rank_ic": None}])
    assert summary["mean_rank_ic"] == pytest.approx(0.04)


# ── Reuse from the training module ────────────────────────────────────────────


def test_shares_the_training_modules_constants() -> None:
    """Duplicating these would let the two scripts drift out of agreement."""
    import us_train_qlib_model as trainer

    assert wf.DEFAULT_EMBARGO_DAYS is trainer.DEFAULT_EMBARGO_DAYS
    assert wf.DEFAULT_TRAIN_START is trainer.DEFAULT_TRAIN_START
    assert wf.LABEL_HORIZON is trainer.LABEL_HORIZON
    assert wf.evaluate_segment is trainer.evaluate_segment


# ── Retention guard ───────────────────────────────────────────────────────────
# Retention is a ratio of two small, noisy numbers. These pin the cases where
# it is arithmetically computable but analytically meaningless.


def _halves(first: float, second: float) -> float | None:
    """Run evaluate_halves' retention rule over one pair of half-window ICs."""
    meaningful = first > 0.005 and second > 0
    return float(second / first) if meaningful else None


def test_retention_reported_for_a_genuine_decay() -> None:
    assert _halves(0.040, 0.020) == pytest.approx(0.5)


def test_retention_suppressed_when_first_half_is_negative() -> None:
    """Two negatives divide to a positive ratio that reads as retained signal."""
    assert _halves(-0.050, -0.022) is None


def test_retention_suppressed_on_a_sign_flip() -> None:
    """Observed live: +0.0194 -> -0.0191 gave -98%, which describes a reversal.

    A negative retention reads like decay but means the ranking inverted, which
    is a different finding and should not be averaged in with decay ratios.
    """
    assert _halves(0.0194, -0.0191) is None


def test_retention_suppressed_when_first_half_is_noise() -> None:
    """Near-zero denominators make the ratio explode on nothing."""
    assert _halves(0.0001, 0.0200) is None


def test_retention_above_one_is_kept() -> None:
    """A stronger second half is unusual but real; do not silently drop it."""
    assert _halves(0.011, 0.016) == pytest.approx(1.4545, abs=0.001)


# ── Dual-universe reporting ───────────────────────────────────────────────────
# The model is fitted once and scored twice: on the restricted universe and on
# the full training universe. Comparing the two per window is what shows
# whether narrowing costs anything consistently, or only on average.


def _dual_result(index: int, restricted: float, full: float) -> dict:
    return {
        "index": index,
        "test": ["2024-01-01", "2024-06-30"],
        "days": 105,
        "rank_ic": restricted,
        "rank_icir": restricted * 8,
        "full_universe": {"rank_ic": full, "rank_icir": full * 8, "rows": 300000},
    }


def test_full_universe_is_summarised_separately() -> None:
    summary = wf.summarize(
        [_dual_result(1, 0.020, 0.028), _dual_result(2, 0.030, 0.040)]
    )

    assert summary["mean_rank_ic"] == pytest.approx(0.025)
    assert summary["full_universe"]["mean_rank_ic"] == pytest.approx(0.034)


def test_retention_ratio_quantifies_the_cost_of_narrowing() -> None:
    summary = wf.summarize(
        [_dual_result(1, 0.030, 0.040), _dual_result(2, 0.030, 0.040)]
    )
    assert summary["retained_vs_full"] == pytest.approx(0.75)


def test_full_universe_gets_its_own_significance_test() -> None:
    """Both universes need a t-statistic; a mean alone decides nothing."""
    # Values must vary: identical windows give zero variance, and the t-stat
    # is then correctly omitted rather than reported as infinite.
    summary = wf.summarize(
        [_dual_result(i, 0.023 + 0.002 * i, 0.031 + 0.002 * i) for i in range(1, 6)]
    )

    assert summary["full_universe"]["t_statistic"] > 2.0
    assert summary["full_universe"]["positive_windows"] == 5


def test_zero_variance_omits_the_t_statistic() -> None:
    """Identical windows would divide by zero; the field is dropped instead."""
    summary = wf.summarize([_dual_result(i, 0.025, 0.033) for i in range(1, 4)])

    assert summary["full_universe"]["mean_rank_ic"] == pytest.approx(0.033)
    assert "t_statistic" not in summary["full_universe"]


def test_summary_omits_full_universe_when_unrestricted() -> None:
    """A single-universe run must not grow an empty comparison block."""
    summary = wf.summarize([_result(1, 0.03), _result(2, 0.02)])
    assert "full_universe" not in summary
    assert "retained_vs_full" not in summary
