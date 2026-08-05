"""Per-ticker market correlation: beta, R-squared, and excess return vs SPY.

Answers a question the per-ticker technical score cannot: how much of a name's
recent move was just the market moving, and how much was specific to the name.

Read beta and R-squared together. Beta alone is misleading when R-squared is
low: a beta of 1.4 on an R-squared of 0.10 means the regression barely explains
the stock, so scaling an index forecast by that beta is not justified. R-squared
is what says whether beta is worth using at all.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Benchmark used for all correlation math.
BENCHMARK_TICKER = "SPY"

# Bars used to estimate beta / R-squared. ~3 months of trading days: long
# enough for a stable estimate, short enough to reflect the current regime.
MARKET_CORR_WINDOW = 60

# Shorter window for excess return, so it describes "this recent move" rather
# than the whole beta estimation period.
MARKET_EXCESS_WINDOW = 20


def compute_market_correlation(
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame,
    *,
    window: int = MARKET_CORR_WINDOW,
    excess_window: int = MARKET_EXCESS_WINDOW,
) -> dict | None:
    """Compute beta, R-squared, and excess return of a stock vs a benchmark.

    beta   = Cov(r_stock, r_index) / Var(r_index)
    R^2    = Cov^2 / (Var(r_stock) * Var(r_index))
    excess = stock cumulative return - beta * index cumulative return

    Returns:
        ``{'beta', 'r2', 'excess_return', 'bars'}``, or None when there is not
        enough overlapping history or the benchmark has no variance.

    Notes:
        Deliberately avoids ``DataFrame.corr()``: the two series have different
        lengths and different halt/holiday gaps, so they must be date-aligned
        first. Writing Cov/Var by hand keeps that alignment step visible.
    """
    if stock_df is None or index_df is None:
        return None
    if "close" not in stock_df.columns or "close" not in index_df.columns:
        return None

    stock_close = pd.Series(stock_df["close"]).astype(float)
    index_close = pd.Series(index_df["close"]).astype(float)

    # Alignment must be by date. Positional alignment silently mismatches bars
    # whenever one side has a gap the other does not, producing a wrong beta.
    if not isinstance(stock_close.index, pd.DatetimeIndex):
        return None
    if not isinstance(index_close.index, pd.DatetimeIndex):
        return None

    # Mismatched tz-awareness makes the inner join drop everything.
    if stock_close.index.tz is not None:
        stock_close.index = stock_close.index.tz_localize(None)
    if index_close.index.tz is not None:
        index_close.index = index_close.index.tz_localize(None)

    stock_returns = stock_close.pct_change()
    index_returns = index_close.pct_change()

    aligned = (
        pd.concat(
            {"stock": stock_returns, "index": index_returns},
            axis=1,
            join="inner",
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(aligned) < window:
        return None

    recent = aligned.tail(window)
    r_stock = recent["stock"].to_numpy(dtype="float64")
    r_index = recent["index"].to_numpy(dtype="float64")

    # ddof=0: describing the realized variation inside this window, not
    # inferring a population parameter.
    var_index = float(np.var(r_index))
    var_stock = float(np.var(r_stock))

    # Benchmark flat across the whole window leaves beta undefined.
    if var_index <= 0.0:
        return None

    cov = float(np.mean((r_stock - r_stock.mean()) * (r_index - r_index.mean())))
    beta = cov / var_index

    # A flat stock leaves R^2 undefined, but beta is legitimately 0.
    if var_stock > 0.0:
        r2 = (cov * cov) / (var_stock * var_index)
        r2 = min(max(r2, 0.0), 1.0)   # guard float error at the boundaries
    else:
        r2 = 0.0

    # Fall back to whatever history exists rather than giving up entirely:
    # beta and R^2 are still worth reporting without the excess figure.
    excess_return = None
    span = min(excess_window, len(aligned))
    if span >= 2:
        tail = aligned.tail(span)
        stock_cum = float((1.0 + tail["stock"]).prod() - 1.0)
        index_cum = float((1.0 + tail["index"]).prod() - 1.0)
        excess_return = stock_cum - beta * index_cum

    return {
        "beta": beta,
        "r2": r2,
        "excess_return": excess_return,
        "bars": len(recent),
    }


def summarize_market_correlation(results: list[dict]) -> dict | None:
    """Aggregate beta/R-squared across a basket to show total market exposure.

    A single name's beta says little. The basket average is the real exposure:
    five names at beta 1.4 are not five independent bets, they are one
    1.4x-levered long on the index.

    Returns:
        ``{'count', 'avg_beta', 'avg_r2'}``, or None when nothing is available.
    """
    betas: list[float] = []
    r2s: list[float] = []

    for item in results or []:
        corr = item.get("market_corr") if isinstance(item, dict) else None
        if not corr:
            continue
        beta = corr.get("beta")
        r2 = corr.get("r2")
        if beta is not None and np.isfinite(beta):
            betas.append(float(beta))
        if r2 is not None and np.isfinite(r2):
            r2s.append(float(r2))

    if not betas:
        return None

    return {
        "count": len(betas),
        "avg_beta": float(np.mean(betas)),
        "avg_r2": float(np.mean(r2s)) if r2s else None,
    }


def format_market_correlation(corr: dict | None) -> str:
    """Render one correlation dict as a compact cell, e.g. ``+9.3%(R2 18 b0.47)``.

    R-squared leads because it gates whether beta means anything. A missing
    beta does not void the cell; a missing R-squared does.
    """
    if not corr:
        return "N/A"

    r2 = corr.get("r2")
    try:
        r2_numeric = float(r2)
    except (TypeError, ValueError):
        return "N/A"

    if not math.isfinite(r2_numeric):
        return "N/A"

    parts = [f"R2 {round(r2_numeric * 100)}"]

    try:
        beta_numeric = float(corr.get("beta"))
    except (TypeError, ValueError):
        beta_numeric = None

    if beta_numeric is not None and math.isfinite(beta_numeric):
        parts.append(f"b{beta_numeric:.2f}")

    detail = " ".join(parts)

    # Excess return is absent when the window was too short.
    try:
        excess_numeric = float(corr.get("excess_return"))
    except (TypeError, ValueError):
        return detail

    if not math.isfinite(excess_numeric):
        return detail

    return f"{excess_numeric * 100:+.1f}%({detail})"


def format_market_exposure_lines(summary: dict | None) -> list[str]:
    """Render the basket-level exposure summary as plain-text body lines."""
    if not summary:
        return []

    avg_beta = summary.get("avg_beta")
    avg_r2 = summary.get("avg_r2")

    line = (
        f"  Across {summary['count']} ticker(s) with correlation data: "
        f"average beta {avg_beta:.2f}"
    )
    if avg_r2 is not None:
        line += f", average R2 {avg_r2 * 100:.0f}"

    return [
        "=== Portfolio Market Exposure ===",
        line,
        "  (Average beta is the basket's net index exposure, not a set of "
        "independent bets. Low R2 means beta explains little.)",
        "",
    ]
