"""Fixed-capacity training: no early stopping, the same tree count everywhere.

Why these tests exist: walk-forward used to grow 1000 trees per window while
production early-stopped at 23-39, so the walk-forward validated a different
model from the one the report would use. fit_fixed_capacity closes that gap,
and only works because of LightGBM behaviour that is easy to get wrong -- the
tests below pin that behaviour down.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")

from us_qlib_lgb_params import DEFAULT_FIXED_TREES, fit_fixed_capacity  # noqa: E402


def _data(seed: int = 0, n_tr: int = 2000, n_va: int = 600):
    rng = np.random.default_rng(seed)
    x_tr = rng.random((n_tr, 5))
    y_tr = x_tr[:, 0] * 3 + rng.normal(0, 0.3, n_tr)
    x_va = rng.random((n_va, 5))
    y_va = x_va[:, 0] * 3 + rng.normal(0, 0.3, n_va)
    d_tr = lgb.Dataset(x_tr, label=y_tr)
    d_va = lgb.Dataset(x_va, label=y_va, reference=d_tr)
    return d_tr, d_va


def _train(callbacks, rounds: int = 300, with_valid: bool = True):
    d_tr, d_va = _data()
    sets, names = ([d_tr, d_va], ["train", "valid"]) if with_valid else ([d_tr], ["train"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lgb.train(
            {"objective": "regression", "verbose": -1, "learning_rate": 0.05},
            d_tr,
            num_boost_round=rounds,
            valid_sets=sets,
            valid_names=names,
            callbacks=callbacks,
        )


def test_no_callback_gives_exactly_num_boost_round_trees() -> None:
    assert _train([]).num_trees() == 300


def test_huge_patience_does_not_disable_truncation() -> None:
    """Raising early_stopping_rounds is not a way to fix capacity.

    The stop condition never fires, but LightGBM still truncates the model to
    best_iteration. Fixed capacity requires leaving the callback out.
    """
    m = _train([lgb.early_stopping(10**9, verbose=False)])
    assert m.num_trees() < 300


def test_train_only_silently_disables_early_stopping() -> None:
    """The mechanism behind the old mismatch.

    Walk-forward has no validation segment. With only the training set to
    watch, LightGBM disables early stopping and grows every round -- which is
    how each walk-forward window ended up with 1000 trees.
    """
    m = _train([lgb.early_stopping(50, verbose=False)], with_valid=False)
    assert m.num_trees() == 300


def test_best_iteration_is_zero_without_early_stopping() -> None:
    """Why metrics record num_trees rather than relying on best_iteration."""
    assert _train([]).best_iteration == 0


# -- fit_fixed_capacity ---------------------------------------------------------


class _FakeLGBModel:
    """Supplies only what fit_fixed_capacity touches: params and _prepare_data."""

    def __init__(self, with_valid: bool = True):
        self.params = {"objective": "regression", "verbose": -1, "learning_rate": 0.05}
        self.model = None
        self._with_valid = with_valid

    def _prepare_data(self, dataset):
        d_tr, d_va = _data()
        return [(d_tr, "train"), (d_va, "valid")] if self._with_valid else [(d_tr, "train")]


@pytest.mark.parametrize("with_valid", [True, False])
def test_same_tree_count_with_or_without_validation(with_valid: bool) -> None:
    """Production has a validation segment and walk-forward does not.

    Both must still come out at the same size, which is the whole point.
    """
    m = _FakeLGBModel(with_valid=with_valid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_fixed_capacity(m, dataset=None, n_trees=DEFAULT_FIXED_TREES)
    assert m.model.num_trees() == DEFAULT_FIXED_TREES


def test_rejects_non_positive_tree_count() -> None:
    with pytest.raises(ValueError):
        fit_fixed_capacity(_FakeLGBModel(), dataset=None, n_trees=0)


def test_saved_model_stays_a_native_lgbmodel_and_pickles() -> None:
    """model_us.pkl is pickled whole, so it must remain qlib's own class."""
    gbdt = pytest.importorskip("qlib.contrib.model.gbdt")

    model = gbdt.LGBModel(loss="mse", num_boost_round=1000)
    fake = _FakeLGBModel()
    model._prepare_data = fake._prepare_data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_fixed_capacity(model, dataset=None, n_trees=25)
    del model._prepare_data  # instance attribute, must not travel with the pickle

    restored = pickle.loads(pickle.dumps(model))
    assert type(restored) is gbdt.LGBModel
    assert restored.model.num_trees() == 25


def test_walk_forward_and_training_share_the_default() -> None:
    """The two entry points must default to the same capacity."""
    import us_train_qlib_model
    import us_walk_forward

    assert us_walk_forward.DEFAULT_FIXED_TREES is DEFAULT_FIXED_TREES
    assert us_train_qlib_model.DEFAULT_FIXED_TREES is DEFAULT_FIXED_TREES
