"""LightGBM hyperparameters for the Qlib US Alpha158 model.

Kept in its own module so the training pipeline and any future online-training
path share one definition instead of drifting apart as two hand-tuned copies.

These start from the A-share values, which were tuned on ~5000 CSI names. The
US S&P 500 universe is a tenth that size, so the regularisation is heavy for
the sample count -- worth revisiting once there is a Rank IC baseline to
compare against, but the right starting point is the known-working config
rather than a fresh guess.
"""

from us_env import env_int

LGB_PARAMS = dict(
    loss="mse",
    colsample_bytree=0.8879,
    learning_rate=0.0421,
    subsample=0.8789,
    lambda_l1=205.6999,
    lambda_l2=580.9768,
    max_depth=8,
    num_leaves=210,
    num_threads=env_int("QLIB_LGB_NUM_THREADS", 4),
    # Only used when fixed_trees is 0: training then falls back to early
    # stopping against the validation segment.
    num_boost_round=1000,
    early_stopping_rounds=50,
)

# Tree count for both production training and walk-forward. 0 in training
# falls back to early stopping. Rationale in fit_fixed_capacity.
DEFAULT_FIXED_TREES = 60


def fit_fixed_capacity(model, dataset, n_trees: int, verbose_eval: int = 20) -> None:
    """Grow exactly *n_trees* trees, no early stopping, into ``model.model``.

    Why this exists (2026-09-28): walk-forward and production were training
    different models. Walk-forward has no validation segment, so LightGBM
    logs "Only training set found, disabling early stopping" and every window
    grew the full 1000 rounds. Production early-stops on validation; the saved
    models hold 23-39 trees (model_us.pkl 23, model_broad.pkl 39). The
    walk-forward figures in docs/ml-findings.md therefore describe a model
    25-40x larger than the one the daily report would have used.

    Early stopping is also unreliable here in its own right. The A-share repo
    measured it collapsing to a single tree in a month where validation Rank
    IC was slightly negative, and measured a fixed 60 at no cost in its
    walk-forward (Rank IC 0.0815 vs 0.0811). 60 is carried over from there;
    it sits just above what US early stopping picked, but is not tuned for
    this universe. Only the walk-forward can say whether it suits.

    Why not a subclass: model_us.pkl is pickled whole, and a subclass would
    have to be importable wherever it is unpickled. Only the fit step is
    replaced; the saved object stays a native LGBModel.

    Why no early-stopping callback at all, rather than a huge patience: with
    the callback present LightGBM still truncates to best_iteration (the
    A-share repo measured 300 rounds keeping 70 trees). qlib's LGBModel.fit
    always builds that callback, which is why fit is bypassed rather than
    configured.
    """
    import lightgbm as lgb

    if int(n_trees) <= 0:
        raise ValueError(f"n_trees must be positive, got {n_trees}")

    ds_l = model._prepare_data(dataset)
    ds, names = list(zip(*ds_l))
    model.model = lgb.train(
        model.params,
        ds[0],
        num_boost_round=int(n_trees),
        valid_sets=ds,
        valid_names=names,
        callbacks=[lgb.log_evaluation(period=verbose_eval)],
    )
