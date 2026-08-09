"""Tests for the Qlib US training pipeline.

Concentrated on the date arithmetic and feature definitions, because those are
where a silent error does the most damage: a wrong embargo leaks future prices
into training and inflates every metric downstream, and a feature with a
negative Ref does the same thing one layer lower. Neither raises.

Training itself is not exercised here -- it takes minutes and needs the full
dataset.
"""

import re
from datetime import datetime, timedelta

import pytest

import us_train_qlib_model as trainer
from us_qlib_lgb_params import LGB_PARAMS


# ── Date arithmetic ───────────────────────────────────────────────────────────


def test_default_train_end_reserves_every_downstream_segment() -> None:
    """Train end must leave room for validation, test, and both embargoes."""
    pred_days, valid_days, embargo = 90, 180, 30

    end = trainer.default_train_end(
        pred_days=pred_days, valid_days=valid_days, embargo_days=embargo
    )

    expected = (
        datetime.now() - timedelta(days=pred_days + valid_days + 2 * embargo)
    ).date()
    assert datetime.strptime(end, "%Y-%m-%d").date() == expected


def test_default_train_end_moves_with_the_calendar() -> None:
    """A hard-coded end is the failure this replaces: it must not be fixed."""
    end = datetime.strptime(trainer.default_train_end(), "%Y-%m-%d")
    assert end < datetime.now()
    # And close enough to today that it clearly tracks it.
    assert (datetime.now() - end).days < 400


def test_default_train_end_without_validation_reserves_less() -> None:
    with_valid = trainer.default_train_end(pred_days=90, valid_days=180, embargo_days=30)
    without = trainer.default_train_end(pred_days=90, valid_days=None, embargo_days=30)
    assert without > with_valid


def test_validation_starts_after_the_embargo() -> None:
    """The gap is what stops forward labels overlapping the training window."""
    start, _ = trainer.derive_valid_period(
        train_end="2025-01-01", pred_start="2026-01-01", valid_days=180, embargo_days=30
    )
    assert start == "2025-01-31"


def test_validation_never_overlaps_the_test_window() -> None:
    """Overlap would mean tuning on the test set."""
    _, end = trainer.derive_valid_period(
        train_end="2025-01-01", pred_start="2025-03-01", valid_days=365, embargo_days=30
    )
    assert end < "2025-03-01"


def test_validation_can_come_back_empty() -> None:
    """Caller decides; the function must not silently produce a bad range."""
    start, end = trainer.derive_valid_period(
        train_end="2025-01-01", pred_start="2025-01-15", valid_days=180, embargo_days=30
    )
    assert start >= end


def test_embargo_exceeds_the_label_horizon() -> None:
    """A 10-session label reaches ~14 calendar days forward.

    An embargo shorter than that leaves the last training samples depending on
    prices inside the validation window.
    """
    horizon_calendar_days = trainer.LABEL_HORIZON * 7 / 5   # sessions -> calendar
    assert trainer.DEFAULT_EMBARGO_DAYS > horizon_calendar_days


# ── Feature definitions ───────────────────────────────────────────────────────


def test_no_feature_looks_into_the_future() -> None:
    """A negative Ref in a feature leaks the answer into the inputs.

    Nothing raises when this happens -- the model simply scores implausibly
    well and the error surfaces only in live trading.
    """
    from us_qlib_handler import EXTRA_FEATURES

    negative_ref = re.compile(r"Ref\([^,)]+,\s*-\d+\s*\)")

    for expression, name in EXTRA_FEATURES:
        assert not negative_ref.search(expression), (
            f"{name} references future data: {expression}"
        )


def test_feature_names_are_unique() -> None:
    from us_qlib_handler import EXTRA_FEATURES

    names = [name for _, name in EXTRA_FEATURES]
    assert len(names) == len(set(names))


def test_market_relative_features_use_the_benchmark() -> None:
    from us_qlib_handler import BENCHMARK, EXTRA_FEATURES

    by_name = dict((name, expr) for expr, name in EXTRA_FEATURES)

    for name in ("IDX_BETA60", "IDX_RESIDSTD60"):
        assert name in by_name
        assert f'ChangeInstrument("{BENCHMARK}"' in by_name[name]


def test_beta_avoids_corr() -> None:
    """qlib 0.9.7's Corr() raises a broadcast error across instruments."""
    from us_qlib_handler import EXTRA_FEATURES

    by_name = dict((name, expr) for expr, name in EXTRA_FEATURES)
    assert "Corr(" not in by_name["IDX_BETA60"]
    assert "Cov(" in by_name["IDX_BETA60"]


def _balanced_denominator(expression: str, start: int) -> str:
    """Return the parenthesised group beginning at *start*.

    A naive `\\([^)]*\\)` stops at the first close paren, which truncates every
    nested call -- `Mean($close,50)` becomes `Mean($close,50`. Denominators
    here are routinely nested, so the group has to be matched by depth.
    """
    depth = 0
    for index in range(start, len(expression)):
        char = expression[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return expression[start + 1:index]
    return expression[start:]


def test_divisions_are_guarded_against_zero() -> None:
    """Every division carries an epsilon or divides by an inherently safe term.

    A zero denominator yields inf/NaN, which propagates through the feature
    matrix. Volume can legitimately be zero on a halted day.
    """
    from us_qlib_handler import EXTRA_FEATURES

    for expression, name in EXTRA_FEATURES:
        for index, char in enumerate(expression):
            if char != "/":
                continue
            if index + 1 >= len(expression) or expression[index + 1] != "(":
                continue

            denominator = _balanced_denominator(expression, index + 1)
            guarded = "1e-12" in denominator
            # Var(...) over 60 sessions is zero only if the benchmark never
            # moved, and that expression carries its own epsilon.
            safe = "Var(" in denominator

            assert guarded or safe, (
                f"{name} divides by an unguarded expression: {denominator}"
            )


def test_no_cjk_in_the_handler() -> None:
    """This module was written fresh, unlike the ported pattern detectors.

    The range is assembled from code points rather than written as a literal
    class: a literal CJK character here would make this very file trip the
    repository-wide hygiene check it exists to complement.
    """
    from pathlib import Path

    cjk = re.compile(f"[{chr(0x4E00)}-{chr(0x9FFF)}{chr(0x3400)}-{chr(0x4DBF)}]")
    source = (Path(__file__).resolve().parents[1] / "us_qlib_handler.py").read_text(
        encoding="utf-8"
    )
    assert not cjk.search(source)


# ── Label configuration ───────────────────────────────────────────────────────


def test_label_horizon_below_two_is_rejected() -> None:
    """Entry is the next open; a 1-session horizon exits on the entry bar."""
    from us_qlib_handler import Alpha158US

    with pytest.raises(ValueError, match="at least 2"):
        Alpha158US(
            instruments="sp500",
            start_time="2024-01-01",
            end_time="2024-06-01",
            label_horizon=1,
        )


def test_unknown_label_mode_is_rejected() -> None:
    from us_qlib_handler import Alpha158US

    handler = Alpha158US.__new__(Alpha158US)
    handler.label_horizon = 10
    handler.label_mode = "nonsense"
    handler.drawdown_penalty = 0.5
    handler.breakout_target = 0.10
    handler.stop_limit = 0.06

    with pytest.raises(ValueError, match="Unsupported label_mode"):
        handler.get_label_config()


def test_label_enters_at_next_open_not_todays_close() -> None:
    """The signal exists only after the close, so today's close is unreachable."""
    from us_qlib_handler import Alpha158US

    handler = Alpha158US.__new__(Alpha158US)
    handler.label_horizon = 10
    handler.label_mode = "return"
    handler.drawdown_penalty = 0.5
    handler.breakout_target = 0.10
    handler.stop_limit = 0.06

    fields, names = handler.get_label_config()
    assert "Ref($open,-1)" in fields[0]
    assert names[0] == "RET10_NEXT_OPEN"


def test_label_modes_produce_distinct_expressions() -> None:
    from us_qlib_handler import Alpha158US

    seen = {}
    for mode in ("return", "risk_adjusted", "breakout_binary"):
        handler = Alpha158US.__new__(Alpha158US)
        handler.label_horizon = 10
        handler.label_mode = mode
        handler.drawdown_penalty = 0.5
        handler.breakout_target = 0.10
        handler.stop_limit = 0.06
        fields, names = handler.get_label_config()
        seen[mode] = (fields[0], names[0])

    assert len({v[0] for v in seen.values()}) == 3
    assert len({v[1] for v in seen.values()}) == 3


# ── Hyperparameters ───────────────────────────────────────────────────────────


def test_lgb_params_are_sane() -> None:
    assert LGB_PARAMS["learning_rate"] > 0
    assert LGB_PARAMS["num_leaves"] > 1
    assert LGB_PARAMS["num_boost_round"] > 0
    assert LGB_PARAMS["num_threads"] >= 1


def test_early_stopping_is_enabled() -> None:
    """1000 rounds without it overfits a universe this size."""
    assert LGB_PARAMS.get("early_stopping_rounds", 0) > 0


# ── Data directory checks ─────────────────────────────────────────────────────


def test_missing_data_dir_is_reported(tmp_path) -> None:
    assert trainer.check_data_dir(str(tmp_path / "nope")) is False


def test_incomplete_data_dir_is_reported(tmp_path) -> None:
    (tmp_path / "features").mkdir()
    assert trainer.check_data_dir(str(tmp_path)) is False


def test_complete_data_dir_passes(tmp_path) -> None:
    for name in ("features", "instruments", "calendars"):
        (tmp_path / name).mkdir()
    (tmp_path / "instruments" / "sp500.txt").write_text(
        "AAPL\t2015-01-01\t2026-01-01\n", encoding="utf-8"
    )
    assert trainer.check_data_dir(str(tmp_path)) is True
