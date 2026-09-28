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

import numpy as np
import pandas as pd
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
    """Kept for the --fixed-trees 0 fallback; the default is fixed capacity.

    1000 rounds without it overfits a universe this size.
    """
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


# ── Extreme label masking ─────────────────────────────────────────────────────
# A +130,638% 10-day label came out of the first broad build: a penny stock's
# reverse split, applied by yfinance to the entry price but not the exit.
# Under MSE one such row outweighs a million ordinary ones.


def _label_frame(values: list[float]) -> "pd.DataFrame":
    import pandas as pd

    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=len(values), freq="B"), ["AAPL"]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame(
        {("label", "RET10"): values}, index=index
    )


def test_extreme_labels_are_masked() -> None:
    from us_qlib_handler import MaskExtremeLabel

    frame = _label_frame([0.05, 1306.0, -0.10, 3.5])
    result = MaskExtremeLabel(max_abs=2.0)(frame)
    column = result[("label", "RET10")]

    assert column.isna().sum() == 2, "both out-of-range values must be masked"
    assert column.iloc[0] == pytest.approx(0.05)
    assert column.iloc[2] == pytest.approx(-0.10)


def test_masking_uses_nan_not_clipping() -> None:
    """A clipped +200% still reads as the strongest buy in the cross-section.

    NaN removes the row instead, which is right: an unexplained extreme is
    not information.
    """
    from us_qlib_handler import MaskExtremeLabel

    result = MaskExtremeLabel(max_abs=2.0)(_label_frame([500.0]))
    value = result[("label", "RET10")].iloc[0]

    assert value != value, "expected NaN, not a clipped value"


def test_plausible_labels_pass_through() -> None:
    from us_qlib_handler import MaskExtremeLabel

    values = [0.15, -0.22, 0.03, -0.08, 1.5]
    result = MaskExtremeLabel(max_abs=2.0)(_label_frame(values))

    assert result[("label", "RET10")].notna().all()


def test_mask_is_not_applied_at_inference() -> None:
    """There is no label to mask when predicting."""
    from us_qlib_handler import MaskExtremeLabel

    assert MaskExtremeLabel().is_for_infer() is False


def test_default_threshold_admits_real_moves_but_not_corruption() -> None:
    """+200% in 10 sessions is rare but real; +13,000% is a data error."""
    from us_qlib_handler import MAX_ABS_LABEL

    assert 1.0 <= MAX_ABS_LABEL <= 5.0


def test_mask_runs_before_dropna_in_the_training_config() -> None:
    """Order matters: reversed, the NaNs this writes survive into training."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "us_train_qlib_model.py"
    ).read_text(encoding="utf-8")

    assert source.index("MaskExtremeLabel") < source.index('"class": "DropnaLabel"')


# ── Outlier handling in evaluation ────────────────────────────────────────────
# MaskExtremeLabel runs in learn_processors and does not touch the DK_I labels
# evaluate_segment reads, so corrupt rows reach scoring intact. One walk-forward
# window reported a decile spread of -241,045,990,400% from exactly this.


class _FakeModel:
    def __init__(self, predictions):
        self._predictions = predictions

    def predict(self, dataset, segment):
        return self._predictions


class _FakeDataset:
    def __init__(self, labels):
        self._labels = labels

    def prepare(self, segment, col_set, data_key):
        import pandas as pd

        return pd.DataFrame({"LABEL0": self._labels})


def _scoring_frames(labels: list[float]):
    """Build prediction/label pairs across enough names per day to score."""
    import numpy as np
    import pandas as pd

    days = pd.date_range("2024-01-01", periods=5, freq="B")
    names = [f"S{i:03d}" for i in range(len(labels) // 5)]
    index = pd.MultiIndex.from_product([days, names], names=["datetime", "instrument"])

    rng = np.random.default_rng(0)
    predictions = pd.Series(rng.normal(size=len(index)), index=index)
    return predictions, pd.Series(labels[: len(index)], index=index)


def test_corrupt_labels_are_dropped_before_scoring() -> None:
    """A 1e12 label must not reach any metric that averages raw returns."""
    import numpy as np

    normal = list(np.random.default_rng(1).normal(0, 0.05, 150))
    normal[7] = 1306.0          # the DFNS-style reverse-split artifact
    predictions, labels = _scoring_frames(normal)

    metrics = trainer.evaluate_segment(
        _FakeModel(predictions), _FakeDataset(labels), "test"
    )

    assert metrics is not None
    spread = metrics["top_bottom_decile_spread"]
    assert abs(spread) < 1.0, f"decile spread {spread} still reflects the outlier"


def test_clean_labels_are_left_alone() -> None:
    import numpy as np

    clean = list(np.random.default_rng(2).normal(0, 0.05, 150))
    predictions, labels = _scoring_frames(clean)

    metrics = trainer.evaluate_segment(
        _FakeModel(predictions), _FakeDataset(labels), "test"
    )

    assert metrics is not None
    assert metrics["rows"] == 150, "no rows should be dropped from clean data"


def test_outlier_removal_is_reported(caplog) -> None:
    """Silent removal would hide a data-quality problem worth knowing about."""
    import numpy as np

    values = list(np.random.default_rng(3).normal(0, 0.05, 150))
    values[3] = 500.0
    predictions, labels = _scoring_frames(values)

    with caplog.at_level("WARNING"):
        trainer.evaluate_segment(_FakeModel(predictions), _FakeDataset(labels), "test")

    assert any("dropped" in record.message for record in caplog.records)


def test_rank_ic_barely_moves_when_an_outlier_is_removed() -> None:
    """Confirms the walk-forward conclusion was not contaminated.

    Rank IC is a rank correlation, so a 1e12 value occupies the same slot as
    a +50% one. This is why the +0.0238 mean survived a window whose decile
    spread was garbage.
    """
    import numpy as np

    base = list(np.random.default_rng(4).normal(0, 0.05, 150))
    corrupted = list(base)
    corrupted[11] = 1e6

    clean_metrics = trainer.evaluate_segment(
        _FakeModel(_scoring_frames(base)[0]), _FakeDataset(_scoring_frames(base)[1]), "test"
    )
    dirty_metrics = trainer.evaluate_segment(
        _FakeModel(_scoring_frames(corrupted)[0]),
        _FakeDataset(_scoring_frames(corrupted)[1]),
        "test",
    )

    assert clean_metrics and dirty_metrics
    assert abs(clean_metrics["rank_ic"] - dirty_metrics["rank_ic"]) < 0.05


# ── Cross-universe evaluation ─────────────────────────────────────────────────
# Training and evaluation universes are separable: a model can learn from 3,000
# names and be judged on the 500 actually traded. Getting this wrong silently
# reports one universe's performance under the other's name.


def test_market_symbols_are_read_from_the_instruments_file(tmp_path) -> None:
    instruments = tmp_path / "instruments"
    instruments.mkdir()
    (instruments / "sp500.txt").write_text(
        "AAPL\t2015-01-01\t2026-01-01\nMSFT\t2015-01-01\t2026-01-01\n",
        encoding="utf-8",
    )

    assert trainer.load_market_symbols(str(tmp_path), "sp500") == {"AAPL", "MSFT"}


def test_missing_market_returns_none_not_empty_set(tmp_path) -> None:
    """None means 'no restriction'; an empty set would score zero names.

    The difference matters: an empty set produces a segment that looks like it
    failed, rather than a configuration error the caller can report.
    """
    (tmp_path / "instruments").mkdir()
    assert trainer.load_market_symbols(str(tmp_path), "nonexistent") is None


def test_evaluation_restricts_to_the_named_universe() -> None:
    """Only the in-scope instruments are scored."""
    import numpy as np
    import pandas as pd

    days = pd.date_range("2024-01-01", periods=4, freq="B")
    names = [f"S{i:03d}" for i in range(30)]
    index = pd.MultiIndex.from_product([days, names], names=["datetime", "instrument"])

    rng = np.random.default_rng(5)
    predictions = pd.Series(rng.normal(size=len(index)), index=index)
    labels = pd.Series(rng.normal(0, 0.05, len(index)), index=index)

    subset = set(names[:25])
    metrics = trainer.evaluate_segment(
        _FakeModel(predictions), _FakeDataset(labels), "test", restrict_to=subset
    )

    assert metrics is not None
    assert metrics["rows"] == 4 * 25, "expected only the in-scope names"


def test_no_overlap_between_universes_is_an_error() -> None:
    """Scoring nothing must not be reported as a result."""
    import numpy as np
    import pandas as pd

    days = pd.date_range("2024-01-01", periods=3, freq="B")
    names = [f"A{i}" for i in range(25)]
    index = pd.MultiIndex.from_product([days, names], names=["datetime", "instrument"])

    rng = np.random.default_rng(6)
    predictions = pd.Series(rng.normal(size=len(index)), index=index)
    labels = pd.Series(rng.normal(0, 0.05, len(index)), index=index)

    metrics = trainer.evaluate_segment(
        _FakeModel(predictions),
        _FakeDataset(labels),
        "test",
        restrict_to={"NOTHING", "MATCHES"},
    )

    assert metrics is None


def test_restriction_is_optional() -> None:
    """Omitting it scores everything, preserving the original behaviour."""
    import numpy as np

    values = list(np.random.default_rng(7).normal(0, 0.05, 150))
    predictions, labels = _scoring_frames(values)

    metrics = trainer.evaluate_segment(
        _FakeModel(predictions), _FakeDataset(labels), "test"
    )

    assert metrics is not None
    assert metrics["rows"] == 150


# ── Residual and industry-relative features ───────────────────────────────────
# Both exist because raw momentum in a large-cap universe largely ranks stocks
# by beta and by sector, neither of which is stock selection.


def test_residual_momentum_subtracts_the_market_component() -> None:
    """Checked against the builder, since the features are off by default."""
    from us_qlib_handler import _residual_momentum

    for window in (60, 120, 250):
        expression = _residual_momentum(window)
        assert 'ChangeInstrument("SPY"' in expression, "must reference the benchmark"
        assert "Cov(" in expression, "beta is needed to scale the market return"


def test_residual_momentum_uses_matching_windows() -> None:
    """A 60-day stock return minus a 120-day market return is meaningless."""
    from us_qlib_handler import _residual_momentum

    for window in (60, 120, 250):
        expression = _residual_momentum(window)
        assert f"Ref($close,{window})" in expression
        assert f",{window})" in expression


def test_experimental_transforms_are_off_by_default() -> None:
    """Measured on this data: adding them took test Rank IC from +0.0291 to
    -0.0091. Off unless US_QLIB_EXTRA_TRANSFORMS is set."""
    from us_qlib_handler import ENABLE_EXTRA_TRANSFORMS, EXTRA_FEATURES

    names = {name for _, name in EXTRA_FEATURES}
    assert "SEPA_MOM60" in names, "the raw momentum features stay"

    if not ENABLE_EXTRA_TRANSFORMS:
        assert not any(n.startswith("RESID_MOM") for n in names)


def test_industry_relative_demeans_within_sector() -> None:
    import pandas as pd
    from us_qlib_handler import IndustryRelative

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02"]), ["AAA", "BBB", "CCC"]],
        names=["datetime", "instrument"],
    )
    frame = pd.DataFrame({("feature", "SEPA_MOM60"): [0.10, 0.20, 0.30]}, index=index)

    processor = IndustryRelative()
    processor._sectors = {"AAA": "Tech", "BBB": "Tech", "CCC": "Energy"}

    result = processor(frame)
    values = result[("feature", "SEPA_MOM60_IND")]

    # Tech mean is 0.15, so AAA is -0.05 and BBB is +0.05.
    assert values.iloc[0] == pytest.approx(-0.05)
    assert values.iloc[1] == pytest.approx(0.05)
    # A single-name sector demeans to zero, which is correct: it has no peers.
    assert values.iloc[2] == pytest.approx(0.0)


def test_unmapped_names_keep_their_raw_value() -> None:
    """Pooling unknown tickers into one bucket would subtract a meaningless mean."""
    import pandas as pd
    from us_qlib_handler import IndustryRelative

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02"]), ["AAA", "ZZZ"]],
        names=["datetime", "instrument"],
    )
    frame = pd.DataFrame({("feature", "SEPA_MOM60"): [0.10, 0.99]}, index=index)

    processor = IndustryRelative()
    processor._sectors = {"AAA": "Tech"}

    result = processor(frame)
    assert result[("feature", "SEPA_MOM60_IND")].iloc[1] == pytest.approx(0.99)


def test_industry_relative_runs_at_inference() -> None:
    """Unlike a label mask, this is a feature transform the model needs when
    predicting -- otherwise it trains on columns that will not exist."""
    from us_qlib_handler import IndustryRelative

    assert IndustryRelative().is_for_infer() is True


def test_industry_relative_is_a_noop_without_sectors(caplog) -> None:
    import pandas as pd
    from us_qlib_handler import IndustryRelative

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02"]), ["AAA"]],
        names=["datetime", "instrument"],
    )
    frame = pd.DataFrame({("feature", "SEPA_MOM60"): [0.10]}, index=index)

    processor = IndustryRelative()
    processor._sectors = {}

    with caplog.at_level("WARNING"):
        result = processor(frame)

    assert ("feature", "SEPA_MOM60_IND") not in result.columns
    assert any("sector" in record.message for record in caplog.records)


def test_industry_relative_only_touches_listed_features() -> None:
    """Volume ratios and volatility are already self-relative."""
    from us_qlib_handler import INDUSTRY_RELATIVE_FEATURES

    assert "VOL_RATIO5_20" not in INDUSTRY_RELATIVE_FEATURES
    assert "RISK_ATR20" not in INDUSTRY_RELATIVE_FEATURES
    assert "SEPA_MOM60" in INDUSTRY_RELATIVE_FEATURES


def test_transforms_reach_both_paths_when_enabled() -> None:
    """Training on columns absent at prediction time is a silent failure, so
    the same processor list must feed learn and infer."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "us_train_qlib_model.py"
    ).read_text(encoding="utf-8")

    assert "infer_processors=extra_processors" in source
    assert "*extra_processors," in source
    assert "ENABLE_EXTRA_TRANSFORMS" in source


# ── Dead feature columns ──────────────────────────────────────────────────────


def _features(dates: int = 3, names: int = 4) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-05", periods=dates), [f"S{i}" for i in range(names)]],
        names=["datetime", "instrument"],
    )
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.random((len(idx), 3)), index=idx, columns=["KMID", "IDX_BETA60", "ROC60"]
    )


def test_healthy_features_have_no_dead_columns() -> None:
    from us_train_qlib_model import find_dead_feature_columns

    assert find_dead_feature_columns(_features()) == {"segment": [], "latest_date": []}


def test_benchmark_missing_outright_kills_the_column() -> None:
    """What ChangeInstrument returns when SPY is not in the store."""
    from us_train_qlib_model import find_dead_feature_columns

    frame = _features()
    frame["IDX_BETA60"] = np.nan
    assert find_dead_feature_columns(frame)["segment"] == ["IDX_BETA60"]


def test_benchmark_stopping_early_is_caught_on_the_last_day() -> None:
    """SPY ends a day early: the segment check alone would pass this."""
    from us_train_qlib_model import find_dead_feature_columns

    frame = _features()
    last = frame.index.get_level_values("datetime").max()
    frame.loc[frame.index.get_level_values("datetime") == last, "IDX_BETA60"] = np.nan
    dead = find_dead_feature_columns(frame)
    assert dead == {"segment": [], "latest_date": ["IDX_BETA60"]}


def test_sparse_column_is_not_dead() -> None:
    """Long lookbacks leave recent listings NaN; one value anywhere is enough."""
    from us_train_qlib_model import find_dead_feature_columns

    frame = _features()
    frame["ROC60"] = np.nan
    frame.iloc[-1, frame.columns.get_loc("ROC60")] = 0.1
    assert find_dead_feature_columns(frame) == {"segment": [], "latest_date": []}


def test_last_day_is_found_by_level_name_not_position() -> None:
    """D.features orders the index [instrument, datetime]; position would pick names."""
    from us_train_qlib_model import find_dead_feature_columns

    frame = _features().swaplevel().sort_index()
    last = frame.index.get_level_values("datetime").max()
    frame.loc[frame.index.get_level_values("datetime") == last, "KMID"] = np.nan
    assert find_dead_feature_columns(frame)["latest_date"] == ["KMID"]
