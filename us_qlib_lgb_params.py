"""LightGBM hyperparameters for the Qlib US Alpha158 model.

Kept in its own module so the training pipeline and any future online-training
path share one definition instead of drifting apart as two hand-tuned copies.

These start from the A-share values, which were tuned on ~5000 CSI names. The
US S&P 500 universe is a tenth that size, so the regularisation is heavy for
the sample count -- worth revisiting once there is a Rank IC baseline to
compare against, but the right starting point is the known-working config
rather than a fresh guess.
"""

import os

LGB_PARAMS = dict(
    loss="mse",
    colsample_bytree=0.8879,
    learning_rate=0.0421,
    subsample=0.8789,
    lambda_l1=205.6999,
    lambda_l2=580.9768,
    max_depth=8,
    num_leaves=210,
    num_threads=int(os.environ.get("QLIB_LGB_NUM_THREADS", "4")),
    num_boost_round=1000,
    early_stopping_rounds=50,
)
