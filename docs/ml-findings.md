# ML confirmation: where it works and where it does not

Measured 2026-08-11. Raw per-window data in `walkforward_broad_vs_sp500.json`.

> **Capacity caveat (2026-09-28).** Every walk-forward number below comes from
> 1000-tree models: with no validation segment LightGBM silently disabled early
> stopping. Production early-stopped at 23-39 trees, so these figures describe
> a model 25-40x larger than the one the report would have used. Both paths now
> grow a fixed 60 trees (`fit_fixed_capacity` in `us_qlib_lgb_params.py`).
> Until the walk-forward is re-run at 60, read the table as evidence about the
> features and universes, not about the deployed model. `--fixed-trees 1000`
> reproduces the old setting.

## Summary

The Qlib/Alpha158 model produces a real cross-sectional signal on a broad US
universe and **no usable signal on the S&P 500**. The overlay is therefore off
by default and must be enabled deliberately via `US_QLIB_PRED_PATH`.

| configuration | training universe | scored on | mean Rank IC | t | positive windows |
|---|---|---|---:|---:|---|
| A | sp500 (497) | sp500 | +0.0131 | +1.06 | 6/9 |
| B | broad (3000) | broad | **+0.0240** | **+5.69** | **9/9** |
| C | broad (3000) | sp500 (497) | +0.0082 | +0.81 | 4/9 |

Walk-forward: 9 expanding windows, 6-month steps, 2022-01 to 2026-06,
30-day embargo between segments, label horizon 10 sessions.

B and C are **the same nine models**, fitted once per window and scored twice.
The only difference is which names are included when computing the metric.

## The difference is real, not noise

Paired test across the nine windows: **t = 2.08**, so the gap between B and C
is statistically significant.

Narrowing 3000 names to 497 makes each daily estimate about `sqrt(3000/497)`
= 2.46x noisier, which alone would widen the spread without moving the mean.
Decomposing the observed change separates the two effects:

```
                 mean ratio    std ratio
pure noise          1.00          2.46
observed            0.34          2.41
```

The std ratio matches the noise prediction almost exactly. **The mean does
not** — it fell to 34%. Noise does not move a mean, so both things are true:
the S&P 500 estimate is genuinely noisier *and* the underlying signal is
genuinely weaker.

## Why this was expected

Not a bug, and not a tuning problem. Price/volume technical features are known
to weaken in large caps:

- **Hong, Lim & Stein (2000)**, *Bad News Travels Slowly*
  ([NBER w6553](https://www.nber.org/papers/w6553)) — momentum profitability
  "declines sharply with firm size" and is strongest where analyst coverage is
  low. The mechanism is gradual information diffusion, which barely operates in
  the most-covered universe in the world.
- **Hou, Xue & Zhang (2020)**, *Replicating Anomalies*
  ([RFS](https://global-q.org/uploads/1/2/2/6/122679606/houxuezhang2020rfs.pdf))
  — with microcaps controlled for, 65% of 452 anomalies fail t>1.96, and **96%
  of the trading-frictions category** — the Alpha158 family — fails.
- **Avramov et al. (2013)** — momentum and volatility anomalies draw their
  profitability from high-credit-risk, illiquid firms, which the S&P 500
  excludes by construction.

The premise that heavy institutional participation should make prices *more*
predictable is inverted: institutional participation improves price discovery,
which removes the predictability.

## The A-share comparison was never like-for-like

The A-share pipeline's working configuration is `market="all"` — the full
~5000-name CN market with a liquidity floor (20-day average turnover above
10M CNY) and **no market-cap filter**. That is a broad universe.

Comparing it against a 497-name US large-cap universe compared two different
experiments. The US broad-universe equivalent (config B) works.

## Realistic expectations

- Documented range for genuine equity factors: **Rank IC 0.02-0.05**
- Large-cap US specifically: expect the **low end, 0.010-0.025**
- Qlib's own LightGBM+Alpha158 benchmark reaches IC 0.0399 on CSI300
  ([Qlib benchmarks](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md)),
  but CSI300 is retail-dominated and not a fair comparator for the S&P 500
- Anything materially above 0.03 on the S&P 500 should be treated as a bug
  until proven otherwise

## Tried and rejected: residual momentum + industry-relative

Both transforms were implemented and measured. **They did not help, and are
off by default** behind `US_QLIB_EXTRA_TRANSFORMS`.

As standalone features they looked excellent — measured on this dataset,
S&P 500, 2024-2026, 312k rows:

| feature | Rank IC | ICIR |
|---|---:|---:|
| raw 60-day momentum | +0.0098 | +0.053 |
| industry-relative | +0.0205 | +0.134 |
| residual (market removed) | +0.0201 | +0.117 |
| both | **+0.0272** | **+0.191** |

Added to the full Alpha158 model, the result went the other way:

| configuration | test Rank IC | ICIR |
|---|---:|---:|
| baseline (broad → sp500) | +0.0291 | +0.217 |
| + residual + industry-relative | **-0.0091** | -0.071 |

**Why the standalone number misled.** A standalone Rank IC answers "how much
does this feature know versus nothing". The question that matters is "how much
does it add to 158 existing features", and those are very different when the
information is already present — residual and raw momentum correlate at 0.91,
and Alpha158 already carries beta and volatility measures. The eleven extra
columns also widened the overfitting surface without adding a row of training
data, against hyperparameters (`lambda_l2=580`) tuned for a 5000-name universe.

**What this does and does not establish.** It shows the transforms did not
help here. It does not show they are harmful: the gap between +0.0291 and
-0.0091 is 0.038, well inside the 0.031 window-to-window standard deviation
measured earlier. Both numbers are single splits, and single splits are
exactly what walk-forward showed to be unreliable.

The veto rule was set in advance — no improvement on the cheap single-split
run means no 7-hour walk-forward — and it fired.

Re-enabling is one environment variable, and may be worth trying on the broad
universe where the signal is real. Re-run the walk-forward before trusting any
result.

## If large-cap signal is wanted later

Two transforms need no new data, both reusing columns `us_qlib_handler.py`
already computes:

1. **Residual momentum** — Blitz, Huij & Martens (2011)
   ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2319861)):
   residualize returns against the market before computing momentum; roughly 2x
   risk-adjusted improvement, mostly via reduced crash risk. `IDX_BETA60` and
   `IDX_RESIDSTD60` already residualize against SPY.
2. **Industry-relative normalization** — Asness, Porter & Stevens
   ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=213872)): split
   each characteristic into within-industry and across-industry components; the
   within-industry version is more precisely estimated. `fetch_us_quote.py`
   already returns a `sector` field.

Requiring paid data, and therefore not attempted: options-implied signals
(volatility smirk, put-call parity deviations) and analyst earnings revisions.
These are large-cap-native edges, since they depend on liquid listed options
and analyst coverage.

**Do not sector-neutralize without checking.** Ehsani, Harvey & Li (2021)
([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3959116)) find it
helps long-short portfolios in ~78% of trials but long-only in only ~20%.

## Reproducing

```bash
python us_qlib_data.py --steps all --universe broad --top-n 3000 --min-price 5
python write_sp500_subset.py
python us_walk_forward.py --market broad --eval-market sp500 --step-months 6 \
    --output walkforward_bc.json
```

Roughly 6-7 hours: each window fits a full LightGBM model on 3000 names.
